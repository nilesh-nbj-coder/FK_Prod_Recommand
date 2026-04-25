from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory

from flipkart.config import Config


class RAGChainBuilder:
    def __init__(self, vector_store):
        self.vector_store = vector_store
        self.model = ChatOpenAI(
            model=Config.OPENAI_MODEL,
            temperature=0.3  # lower = better factual consistency for RAG
        )
        self.history_store = {}

    def _get_history(self, session_id: str) -> BaseChatMessageHistory:
        if session_id not in self.history_store:
            self.history_store[session_id] = ChatMessageHistory()
        return self.history_store[session_id]

    def _format_docs(self, docs):
        return "\n\n".join(doc.page_content for doc in docs)

    def build_chain(self):
        retriever = self.vector_store.as_retriever(search_kwargs={"k": 3})

        # 🔹 Step 1: Condense question (history-aware)
        condense_prompt = ChatPromptTemplate.from_messages([
            ("system", "Rewrite the user query into a standalone question."),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}")
        ])

        condense_chain = (
            condense_prompt
            | self.model
            | RunnableLambda(lambda x: x.content)
        )

        # 🔹 Step 2: Retrieve docs
        retrieval_chain = (
            condense_chain
            | retriever
        )

        # 🔹 Step 3: QA prompt
        qa_prompt = ChatPromptTemplate.from_messages([
                        ("system",
                        """You're an e-commerce assistant. Use ONLY the provided context to answer.
                    Be concise, factual, and helpful. CONTEXT: {context} """),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}")
        ])

        # 🔹 Step 4: Full RAG pipeline
        rag_chain = (
            {
                "context": retrieval_chain | RunnableLambda(self._format_docs),
                "input": RunnablePassthrough(),
                "chat_history": RunnablePassthrough()
            }
            | qa_prompt
            | self.model
        )

        return RunnableWithMessageHistory(
            rag_chain,
            self._get_history,
            input_messages_key="input",
            history_messages_key="chat_history",
            output_messages_key="content"
        )