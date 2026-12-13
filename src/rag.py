from collections.abc import Sequence
from typing import Any, cast

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import Runnable, RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from pydantic import BaseModel, Field

from src.rag_context import (
    DEFAULT_MAX_CONTEXT_TOKENS,
    ChunkLookupStore,
    expand_neighbor_chunks,
    format_context_docs,
)

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
vectorstore = Chroma(
    collection_name="freshman_modules",
    embedding_function=embeddings,
    persist_directory="./chroma_db",
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})


def format_docs(docs: Sequence[Document]) -> str:
    """Format retrieved chunks with module, section, and page citations."""
    return format_context_docs(docs)


def expand_with_neighbors(
    docs: Sequence[Document],
    vectorstore: ChunkLookupStore,
    forward_steps: int = 1,
    backward_steps: int = 1,
    max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS,
) -> list[Document]:
    """Expand retrieved chunks bidirectionally via metadata neighbor links."""
    return expand_neighbor_chunks(
        docs,
        vectorstore,
        forward_steps=forward_steps,
        backward_steps=backward_steps,
        max_context_tokens=max_context_tokens,
    )


class CitedAnswer(BaseModel):
    """Answer to the student's question with exact textbook citations."""

    answer: str = Field(
        description="The direct answer to the question based strictly on the context."
    )
    module: str = Field(
        description="The textbook module where the answer was found, e.g. 'History', 'Physics'."
    )
    page_numbers: list[int] = Field(
        description="List of exact page numbers containing the evidence, e.g. [79]."
    )
    confidence: str = Field(description="Confidence level: 'high', 'medium', or 'low'.")


prompt_template = """You are an academic tutor for Ethiopian university freshman students.
Answer the question clearly and concisely based ONLY on the following textbook context.
Always cite the module and page number where you found the information.
If the answer cannot be found in the context, say "I cannot find this information in the provided textbook."

Context:
{context}

Question: {question}

Answer (with citation):"""

prompt = ChatPromptTemplate.from_template(prompt_template)

# 1. Models
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
structured_llm = llm.with_structured_output(CitedAnswer)

# 2. Contextualize Chain (for history rephrasing)
contextualize_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Given a chat history and the latest user question which might reference context "
            "in the chat history, formulate a standalone question that can be understood "
            "without the chat history. Do NOT answer the question, just reformulate it if needed "
            "and otherwise return it as is.",
        ),
        MessagesPlaceholder("chat_history"),
        ("human", "{question}"),
    ]
)
rephrase_chain: Runnable[dict[str, Any], str] = contextualize_prompt | llm | StrOutputParser()

# 3. QA Answer Chain
qa_system_prompt = """You are an academic tutor for Ethiopian university freshman students.
Answer the question clearly and concisely based ONLY on the following textbook context.
Always cite the module and page number where you found the information.
If the answer cannot be found in the context, say "I cannot find this information in the provided textbook."

Context:
{context}"""

qa_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", qa_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{question}"),
    ]
)
answer_chain: Runnable[dict[str, Any], Any] = qa_prompt | structured_llm


def get_rag_chain(module: str | None = None) -> Runnable[str, Any]:
    """Build a standalone single-turn RAG chain optionally filtered by module."""
    search_kwargs: dict[str, Any] = {"k": 3}
    if module:
        search_kwargs["filter"] = {"module": module}

    module_retriever = vectorstore.as_retriever(search_kwargs=search_kwargs)

    rag_chain: Runnable[str, Any] = (
        {"context": module_retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | structured_llm
    )
    return rag_chain


if __name__ == "__main__":
    chat_history: list[BaseMessage] = []
    print("Freshman RAG Tutor is ready! (Type 'exit' to quit)\n")

    while True:
        user_input = input("You: ").strip()
        if not user_input or user_input.lower() in ["exit", "quit", "q"]:
            break

        try:
            # 1. Rephrase if we have history
            if chat_history:
                search_query = str(
                    rephrase_chain.invoke(
                        {
                            "chat_history": chat_history,
                            "question": user_input,
                        }
                    )
                ).strip()
                print(f"   (Searching database for: '{search_query}')")
            else:
                search_query = user_input

            # 2. Retrieve relevant chunks & expand boundaries
            raw_docs = retriever.invoke(search_query)
            docs = expand_with_neighbors(raw_docs, vectorstore)
            context = format_docs(docs)

            # 3. Generate grounded answer
            response = cast(
                CitedAnswer,
                answer_chain.invoke(
                    {
                        "context": context,
                        "chat_history": chat_history,
                        "question": user_input,
                    }
                ),
            )

            # 4. Print response
            print(f"\nTutor: {response.answer}")
            print(
                f"[{response.module} | Pages: {response.page_numbers} | "
                f"Confidence: {response.confidence}]\n"
            )

            # 5. Append to history for the next turn
            chat_history.append(HumanMessage(content=user_input))
            chat_history.append(AIMessage(content=response.answer))

        except Exception as exc:
            print(f"\nTransient API error ({exc}). Please try asking again!\n")
