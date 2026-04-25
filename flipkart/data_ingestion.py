from langchain_astradb import AstraDBVectorStore
from flipkart.data_converter import DataConverter
from flipkart.config import Config
from langchain_openai import OpenAIEmbeddings


class DataIngestor:
    def __init__(self):
        self.embedding=OpenAIEmbeddings(model=Config.OPENAI_EMBEDDINGS_MODEL)
        self.vstore=AstraDBVectorStore(
            embedding=self.embedding,
            collection_name="flipkart_database",
            api_endpoint=Config.ASTRA_DB_API_ENDPOINT,
            token=Config.ASTRA_DB_APPLICATION_TOKEN,
            namespace=Config.ASTRA_DB_KEYSPACE
        )
        
    def ingest(self,load_existing=True):
       
        if load_existing==True:
            return self.vstore
        
        docs=DataConverter("data/flipkart_product_review.csv").convert_To_Document()
        self.vstore.add_documents(documents=docs)            
        return self.vstore
    
