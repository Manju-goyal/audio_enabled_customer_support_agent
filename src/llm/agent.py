"""
LLM Agent with RAG Tool Integration

This module defines the customer support agent that uses a Language Model
with Retrieval-Augmented Generation (RAG) capabilities.

Students should implement the RAG tool function and complete the agent setup.
"""

from abc import ABC, abstractmethod
import asyncio
import logging
import os
from pathlib import Path
from typing import Optional, Dict, Any, List

from openai import OpenAI


logger = logging.getLogger(__name__)


class BaseAgent(ABC):
    """
    Abstract base class for LLM agents.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the agent.
        
        Args:
            config: Configuration dictionary containing LLM settings, prompts, etc.
        """
        self.config = config or {}
        self.is_initialized = False
    
    @abstractmethod
    async def initialize(self) -> None:
        """Initialize the agent with LLM and tools."""
        pass
    
    @abstractmethod
    async def process_query(self, text: str, **kwargs) -> str:
        """
        Process a text query and return a response.
        
        Args:
            text: Input text from the user
            **kwargs: Additional context or parameters
            
        Returns:
            str: Agent's response
        """
        pass
    
    @abstractmethod
    async def cleanup(self) -> None:
        """Cleanup resources."""
        pass


class CustomerSupportAgent(BaseAgent):
    """Ground OpenAI-generated customer support answers in retrieved articles."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        self.llm = None
        self.knowledge_base = None
        self.collection = None
        self.chroma_client = None
        
    async def initialize(self) -> None:
        """
        TODO: Initialize the customer support agent.
        
        Steps:
        1. Initialize the LLM (e.g., OpenAI, Anthropic, local models)
        2. Set up the knowledge base/vector store
        3. Create RAG tool
        4. Create ReAct agent with tools
        5. Set up agent executor
        """
        await self._setup_knowledge_base()

        api_key = (
            self.config.get("api_key")
            or os.getenv("OPENAI_API_KEY")
            or os.getenv("LLM_API_KEY")
        )
        if api_key:
            self.llm = OpenAI(api_key=api_key)

        self.is_initialized = True
    
    async def _setup_knowledge_base(self) -> None:
        """
        Set up the knowledge base for RAG using ChromaDB.

        Falls back to in-memory keyword retrieval if ChromaDB is unavailable.
        """
        knowledge_documents = self._get_customer_support_documents()
        self.knowledge_base = knowledge_documents

        try:
            import hashlib
            import chromadb

            db_path = Path(__file__).resolve().parents[2] / "data" / "chroma_db"
            db_path.mkdir(parents=True, exist_ok=True)

            self.chroma_client = chromadb.PersistentClient(path=str(db_path))
            collection_name = "customer_support_kb"

            try:
                self.collection = self.chroma_client.get_collection(collection_name)
                if self.collection.count() > 0:
                    logger.info(
                        "Knowledge base already exists with %s documents",
                        self.collection.count(),
                    )
                    return
            except Exception:
                self.collection = self.chroma_client.create_collection(
                    name=collection_name,
                    metadata={"description": "Customer support knowledge base"}
                )

            logger.info(
                "Ingesting %s documents into knowledge base",
                len(knowledge_documents),
            )

            documents = []
            metadatas = []
            ids = []

            for i, doc_data in enumerate(knowledge_documents):
                doc_id = f"doc_{i}_{hashlib.md5(doc_data['content'].encode()).hexdigest()[:8]}"
                documents.append(doc_data['content'])
                metadatas.append({
                    'category': doc_data['category'],
                    'title': doc_data['title'],
                    'doc_id': doc_id
                })
                ids.append(doc_id)

            self.collection.add(
                documents=documents,
                metadatas=metadatas,
                ids=ids
            )

            logger.info("Successfully ingested %s documents into ChromaDB", len(documents))

        except Exception as e:
            logger.warning(
                "ChromaDB unavailable; using in-memory retrieval: %s",
                e,
            )
            self.collection = None
    
    def _get_customer_support_documents(self) -> List[Dict[str, str]]:
        """
        Predefined customer support knowledge base.
        
        This is the definitive knowledge base that students will work with.
        Do not modify these documents - they form the complete knowledge base.
        """
        return [
            # Return Policy
            {
                "title": "Return Policy Overview",
                "category": "returns",
                "content": "We offer a 30-day return policy for all products purchased from our store. Items must be in original condition with all tags and packaging intact. Returns are processed within 5-7 business days of receiving the returned item. Refunds are issued to the original payment method."
            },
            {
                "title": "Return Process Steps",
                "category": "returns", 
                "content": "To initiate a return: 1) Log into your account and go to Order History, 2) Select the order and click 'Return Items', 3) Choose the items to return and reason, 4) Print the prepaid return label, 5) Pack items securely and attach the label, 6) Drop off at any UPS location or schedule pickup."
            },
            {
                "title": "Non-Returnable Items",
                "category": "returns",
                "content": "The following items cannot be returned: personalized or customized products, perishable goods, digital downloads, gift cards, intimate apparel, and items marked as final sale. Health and safety regulations prevent returns of opened cosmetics and personal care items."
            },
            
            # Shipping Information
            {
                "title": "Shipping Methods and Times",
                "category": "shipping",
                "content": "We offer multiple shipping options: Standard shipping (5-7 business days, free on orders over $50), Express shipping (2-3 business days, $12.99), Next-day shipping (1 business day, $24.99). All orders placed before 2 PM EST ship the same day."
            },
            {
                "title": "International Shipping",
                "category": "shipping",
                "content": "We ship internationally to over 50 countries. International shipping takes 7-14 business days via DHL Express. Shipping costs vary by destination and are calculated at checkout. Customers are responsible for customs fees and import duties. Some restrictions apply to certain products and countries."
            },
            {
                "title": "Order Tracking",
                "category": "shipping",
                "content": "Once your order ships, you'll receive a tracking number via email. Track your package using the tracking number on our website or the carrier's website. You can also track orders by logging into your account and viewing Order History. Tracking updates may take 24 hours to appear."
            },
            
            # Customer Support
            {
                "title": "Contact Information",
                "category": "support",
                "content": "Customer support is available 24/7 via multiple channels: Phone: 1-800-HELP-NOW (1-800-435-7669), Email: support@company.com, Live chat on our website (available 6 AM - 12 AM EST), or submit a support ticket through your account dashboard."
            },
            {
                "title": "Response Times",
                "category": "support",
                "content": "Our support team response times: Live chat - immediate during business hours, Phone support - average wait time under 3 minutes, Email support - response within 4 hours during business days, Support tickets - response within 24 hours. Premium customers receive priority support with faster response times."
            },
            
            # Warranty and Technical Support
            {
                "title": "Product Warranty",
                "category": "warranty",
                "content": "All products come with a manufacturer's warranty. Electronics have 1-year warranty covering defects and malfunctions. Apparel and accessories have 90-day warranty against material defects. Warranty claims require proof of purchase and must be initiated within the warranty period."
            },
            {
                "title": "Technical Support",
                "category": "technical",
                "content": "Free technical support is available for all electronic products. Our certified technicians provide assistance with setup, troubleshooting, and software issues. Technical support is available Monday-Friday 8 AM - 8 PM EST via phone or email. We also offer remote assistance for compatible devices."
            },
            
            # Account and Orders
            {
                "title": "Account Management",
                "category": "account",
                "content": "Manage your account online: Update personal information and addresses, view order history and tracking, manage payment methods, set communication preferences, download invoices and receipts. Account changes may take up to 24 hours to reflect across all systems."
            },
            {
                "title": "Order Modifications",
                "category": "orders",
                "content": "Orders can be modified or canceled within 1 hour of placement if not yet processed. Contact customer service immediately to make changes. Once an order is processed and shipped, it cannot be modified. You can return unwanted items following our return policy."
            },
            
            # Payment and Billing
            {
                "title": "Payment Methods",
                "category": "payment",
                "content": "We accept all major credit cards (Visa, MasterCard, American Express, Discover), PayPal, Apple Pay, Google Pay, and Buy Now Pay Later options through Klarna and Afterpay. Gift cards and store credit can also be used for purchases. Payment is processed securely using 256-bit SSL encryption."
            },
            {
                "title": "Billing and Invoices",
                "category": "billing",
                "content": "Billing occurs when your order ships. You'll receive an email confirmation with invoice details. Invoices are available in your account under Order History. For business purchases, we can provide detailed invoices with tax information. Contact our billing department for any payment disputes or questions."
            },
            
            # Product Information
            {
                "title": "Product Availability",
                "category": "products",
                "content": "Product availability is updated in real-time on our website. If an item shows as 'In Stock', it's available for immediate shipping. 'Limited Stock' means fewer than 10 items remaining. 'Pre-order' items will ship on the specified release date. Out of stock items can be added to your wishlist for restock notifications."
            },
            {
                "title": "Size and Fit Guide",
                "category": "products",
                "content": "Each product page includes detailed size charts and fit information. For apparel, we recommend checking measurements against our size guide rather than relying on size labels from other brands. If you're between sizes, we generally recommend sizing up. Our customer service team can provide personalized fit recommendations."
            }
        ]
    
    def _rag_search_sync(self, query: str) -> str:
        """Synchronous wrapper for tool compatibility."""
        if not query or not query.strip():
            return "Please provide a valid query."

        if hasattr(self, 'collection') and self.collection is not None:
            try:
                results = self.collection.query(
                    query_texts=[query],
                    n_results=int(self.config.get("top_k", 3)),
                    include=['documents', 'metadatas', 'distances']
                )

                documents = results.get('documents', [[]])[0]
                metadatas = results.get('metadatas', [[]])[0]
                distances = results.get('distances', [[]])[0]

                if not documents:
                    return "I could not find relevant information for your query."

                max_distance = float(self.config.get("max_distance", 1.5))
                formatted_results = []
                for idx, (doc, meta, distance) in enumerate(zip(documents, metadatas, distances), start=1):
                    if distance is not None and distance > max_distance:
                        continue
                    title = meta.get('title', f'Document {idx}') if isinstance(meta, dict) else f'Document {idx}'
                    category = meta.get('category', 'general') if isinstance(meta, dict) else 'general'
                    formatted_results.append(
                        f"[{idx}] {title} | Category: {category} | Similarity distance: {distance:.4f}\n{doc}"
                    )

                if formatted_results:
                    return "\n\n".join(formatted_results)
            except Exception as exc:
                logger.warning(
                    "ChromaDB query failed; using keyword retrieval: %s",
                    exc,
                )

        docs = self.knowledge_base or []
        query_terms = [token for token in query.lower().split() if token]
        if not docs or not query_terms:
            return "Knowledge base not available."

        scored = []
        for doc in docs:
            haystack = f"{doc.get('title', '')} {doc.get('category', '')} {doc.get('content', '')}".lower()
            score = sum(1 for token in query_terms if token in haystack)
            if score > 0:
                scored.append((score, doc))

        if not scored:
            return "I could not find relevant information for your query."

        scored.sort(key=lambda item: item[0], reverse=True)
        top_docs = scored[: int(self.config.get("top_k", 3))]

        return "\n\n".join(
            f"[{idx}] {doc['title']} | Category: {doc['category']}\n{doc['content']}"
            for idx, (_, doc) in enumerate(top_docs, start=1)
        )
    
    async def _rag_search(self, query: str) -> str:
        """
        TODO: Implement embedding-based retrieval from ChromaDB.
        
        The knowledge base is already set up with documents and embeddings.
        You need to implement the search logic to retrieve relevant information.
        
        Args:
            query: Search query from the user (e.g., "What is your return policy?")
            
        Returns:
            str: Formatted relevant information from the knowledge base
            
        Available resources:
        - self.collection: ChromaDB collection with embedded documents
        - self.embedding_model: SentenceTransformer model for creating query embeddings
        
        Implementation steps:
        1. Use ChromaDB's query method to search for relevant documents
        2. Retrieve top 3-5 most relevant documents
        3. Format the results into a readable response
        4. Include document titles and categories for context
        
        ChromaDB query example:
        ```python
        results = self.collection.query(
            query_texts=[query],
            n_results=3,
            include=['documents', 'metadatas', 'distances']
        )
        ```
        
        The results structure:
        - results['documents'][0]: List of document contents
        - results['metadatas'][0]: List of metadata (title, category)
        - results['distances'][0]: List of similarity distances (lower = more similar)
        """
        return self._rag_search_sync(query)
    
    async def process_query(self, text: str, **kwargs) -> str:
        if not self.is_initialized:
            raise RuntimeError("Agent not initialized")
        
        if not text or not text.strip():
            return "Please share your question so I can help you."

        rag_context = await self._rag_search(text)
        if self.llm is None:
            return (
                "LLM is not configured. Here is the relevant information retrieved "
                f"from the support knowledge base:\n\n{rag_context}"
            )

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a customer support assistant. Answer clearly and concisely "
                    "using the supplied knowledge-base context. Do not invent policies, "
                    "prices, or contact details. If the context does not answer the "
                    "question, say so and suggest contacting customer support."
                ),
            }
        ]
        history = kwargs.get("history", [])
        if isinstance(history, list):
            for item in history:
                if (
                    isinstance(item, dict)
                    and item.get("role") in {"user", "assistant"}
                    and isinstance(item.get("content"), str)
                    and item["content"].strip()
                ):
                    messages.append(
                        {"role": item["role"], "content": item["content"]}
                    )

        messages.append(
            {
                "role": "user",
                "content": (
                    f"Question: {text}\n\n"
                    f"Knowledge-base context:\n{rag_context}"
                ),
            }
        )
        response = await asyncio.to_thread(
            self.llm.chat.completions.create,
            model=self.config.get("model", "gpt-4o-mini"),
            messages=messages,
            temperature=float(self.config.get("temperature", 0.3)),
        )
        answer = response.choices[0].message.content
        if not answer or not answer.strip():
            raise RuntimeError("The language model returned an empty response.")
        return answer.strip()
    
    async def cleanup(self) -> None:
        if self.llm is not None:
            self.llm.close()
        self.llm = None
        self.knowledge_base = None
        self.collection = None
        self.chroma_client = None
        self.is_initialized = False