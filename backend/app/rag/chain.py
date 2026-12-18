"""STEP 4 + 5 — RETRIEVE and GENERATE (the heart of RAG)

The whole pipeline is a LangChain Expression Language (LCEL) chain.
`|` pipes the output of one step into the next:

    question
       │
       ├──► retriever ──────────────► docs   (top-k similar chunks)
       └──► passthrough ────────────► question
                                       │
                  format docs into a numbered context string
                                       │
                          prompt  ──►  LLM  ──►  answer (str)

The final output is a dict: {"question", "docs", "answer"}
so the API can return both the answer AND the sources it was based on.
"""

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import (
    Runnable,
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
)

# The prompt is where you "ground" the model: tell it to rely on the context
# and to admit when the answer isn't there. This reduces hallucination.
RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful assistant that answers questions about the user's documents.\n"
            "Use ONLY the context below to answer. If the context does not contain the "
            "answer, say you couldn't find it in the uploaded documents — do not guess.\n"
            "Cite the sources you used with their numbers, like [1] or [2].\n\n"
            "Context:\n{context}",
        ),
        ("human", "{question}"),
    ]
)


def format_docs(docs: list[Document]) -> str:
    """Number each chunk so the LLM can cite it as [1], [2], ..."""
    parts = []
    for i, doc in enumerate(docs, start=1):
        name = doc.metadata.get("source_name", "unknown")
        page = doc.metadata.get("page")
        label = f"{name}, page {page}" if page else name
        parts.append(f"[{i}] ({label})\n{doc.page_content}")
    return "\n\n".join(parts)


def build_rag_chain(retriever: BaseRetriever, llm: BaseChatModel) -> Runnable:
    # Sub-chain: context + question -> prompt -> LLM -> plain string
    answer_chain = (
        RunnableLambda(
            lambda x: {"context": format_docs(x["docs"]), "question": x["question"]}
        )
        | RAG_PROMPT
        | llm
        | StrOutputParser()
    )

    return (
        # Run retrieval and keep the original question, in parallel.
        RunnableParallel(docs=retriever, question=RunnablePassthrough())
        # Add an "answer" key while keeping "docs" and "question".
        | RunnablePassthrough.assign(answer=answer_chain)
    )
