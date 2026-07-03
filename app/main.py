from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from elasticsearch import Elasticsearch, NotFoundError
import os
import logging
from contextlib import asynccontextmanager
import time
from typing import Optional, List

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Environment variables with defaults matching Helm/Compose values
ES_HOST = os.getenv("ELASTICSEARCH_HOST", "elasticsearch-master:9200")
ES_SCHEME = os.getenv("ELASTICSEARCH_SCHEME", "http")
MAX_RETRIES = int(os.getenv("ES_MAX_RETRIES", "15"))
RETRY_DELAY = int(os.getenv("ES_RETRY_DELAY", "5"))

# ===== Pydantic Models =====

class CityPopulation(BaseModel):
    city: str
    population: int

class CityResponse(BaseModel):
    city: str
    population: int

class HealthResponse(BaseModel):
    status: str
    database: str
    version: Optional[str] = None

class CityListResponse(BaseModel):
    total: int
    cities: List[CityResponse]

# Global client reference
es_client: Optional[Elasticsearch] = None

# ===== Elasticsearch Helpers =====

def create_elasticsearch_client() -> Optional[Elasticsearch]:
    """Create and test Elasticsearch client connection"""
    try:
        es = Elasticsearch(
            [f"{ES_SCHEME}://{ES_HOST}"],
            retry_on_timeout=True,
            max_retries=3,
            request_timeout=30,
            maxsize=25,  # Connection pool size for production workloads
            http_compress=True  # Reduce network bandwidth
        )
        
        if es.ping():
            logger.info(f"✅ Successfully connected to Elasticsearch at {ES_HOST}")
            return es
        else:
            logger.error(f"❌ Cannot ping Elasticsearch at {ES_HOST}")
            return None
    except Exception as e:
        logger.error(f"❌ Elasticsearch connection error: {e}")
        return None

def initialize_elasticsearch_index(es: Elasticsearch) -> bool:
    """Create cities index if it doesn't exist with proper mappings"""
    try:
        if not es.indices.exists(index="cities"):
            # MODERN ELASTICSEARCH 8.X SYNTAX - PASS KEYWORDS DIRECTLY, NO 'body'
            es.indices.create(
                index="cities",
                settings={
                    "number_of_shards": 1,
                    "number_of_replicas": 1,
                    "analysis": {
                        "normalizer": {
                            "lowercase_normalizer": {
                                "type": "custom",
                                "filter": ["lowercase"]
                            }
                        }
                    }
                },
                mappings={
                    "properties": {
                        "city": {
                            "type": "keyword",
                            "normalizer": "lowercase_normalizer" # Case-insensitive index match flex
                        },
                        "population": {
                            "type": "integer"
                        },
                        "updated_at": {
                            "type": "date"
                        }
                    }
                }
            )
            logger.info("✅ Cities index created successfully with lowercase normalizer")
        else:
            logger.info("ℹ️ Cities index already exists")
        return True
    except Exception as e:
        logger.error(f"❌ Index creation error: {e}")
        return False

# ===== FastAPI Lifespan Manager =====

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Modern FastAPI lifespan context manager for startup/shutdown.
    Handles database connection backoffs gracefully.
    """
    global es_client
    
    # --- STARTUP: Connect to Elasticsearch with retry logic ---
    logger.info("🚀 Starting Population Management API...")
    logger.info(f"📡 Attempting to connect to Elasticsearch at {ES_HOST}")
    
    attempt = 0
    connected = False
    
    while attempt < MAX_RETRIES and not connected:
        attempt += 1
        logger.info(f"🔄 Connection attempt {attempt}/{MAX_RETRIES}")
        
        es_client = create_elasticsearch_client()
        
        if es_client:
            if initialize_elasticsearch_index(es_client):
                connected = True
                logger.info(f"✅ API ready to serve requests (attempt {attempt})")
                break
        
        if attempt < MAX_RETRIES:
            logger.info(f"⏳ Datastore not ready. Retrying in {RETRY_DELAY} seconds...")
            time.sleep(RETRY_DELAY)
    
    if not connected:
        logger.error("❌ Failed to connect to Elasticsearch after all retries. API launching in degraded mode.")
    
    # Yield control back to FastAPI to handle incoming traffic
    yield
    
    # --- SHUTDOWN: Clean up resources ---
    logger.info("🛑 Shutting down API...")
    if es_client:
        es_client.close()
        logger.info("✅ Elasticsearch connection closed cleanly")

# ===== FastAPI App Initializer =====

app = FastAPI(
    title="Population Management API",
    version="1.0.0",
    description="SRE Challenge API for managing city populations",
    lifespan=lifespan
)

# ===== API ENDPOINTS =====

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint with database connection monitoring"""
    if es_client and es_client.ping():
        info = es_client.info()
        return {
            "status": "OK",
            "database": "connected",
            "version": info.get("version", {}).get("number")
        }
    return {
        "status": "ERROR",
        "database": "disconnected",
        "version": None
    }

@app.post("/city", status_code=201)
async def upsert_city(city_data: CityPopulation):
    """Upsert a city's population mapping (Idempotent operation)"""
    try:
        if not es_client:
            raise HTTPException(
                status_code=503,
                detail="Database connection unavailable - please try again later"
            )
        
        doc_id = city_data.city.lower()
        
        # Pydantic v2 method .model_dump() replaces deprecated .dict()
        doc_data = city_data.model_dump()
        doc_data["updated_at"] = "now"  # Handled natively by Elasticsearch date mapping
        
        # MODERN ELASTICSEARCH 8.X SYNTAX - USE 'document' PARAMETER
        result = es_client.index(
            index="cities",
            id=doc_id,
            document=doc_data,
            refresh="wait_for"  # Read-after-write consistency guard
        )
        
        return {
            "status": "success",
            "message": f"City '{city_data.city}' population updated",
            "result": result['result'],
            "id": doc_id,
            "version": result['_version']
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error upserting city '{city_data.city}': {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Database infrastructure write error: {str(e)}"
        )

@app.get("/city/{city_name}", response_model=CityResponse)
async def get_city(city_name: str):
    """Get population metadata for a specific city"""
    try:
        if not es_client:
            raise HTTPException(
                status_code=503,
                detail="Database connection unavailable"
            )
        
        result = es_client.get(
            index="cities",
            id=city_name.lower()
        )
        
        return {
            "city": result['_source']['city'],
            "population": result['_source']['population']
        }
    except NotFoundError:
        raise HTTPException(
            status_code=404,
            detail=f"City '{city_name}' not found"
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error fetching city '{city_name}': {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Database infrastructure read error: {str(e)}"
        )

@app.get("/cities", response_model=CityListResponse)
async def list_cities(limit: int = 100, offset: int = 0):
    """List all indexed cities with structured pagination options"""
    try:
        if not es_client:
            raise HTTPException(status_code=503, detail="Database unavailable")
        
        result = es_client.search(
            index="cities",
            query={"match_all": {}},
            size=limit,
            from_=offset,
            sort=[{"city.keyword": {"order": "asc"}}]
        )
        
        cities = [
            CityResponse(
                city=hit['_source']['city'],
                population=hit['_source']['population']
            )
            for hit in result['hits']['hits']
        ]
        
        return {
            "total": result['hits']['total']['value'],
            "cities": cities
        }
    except Exception as e:
        logger.error(f"Error listing cities: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/city/{city_name}")
async def delete_city(city_name: str):
    """Evict a city from the datastore"""
    try:
        if not es_client:
            raise HTTPException(status_code=503, detail="Database unavailable")
        
        result = es_client.delete(
            index="cities",
            id=city_name.lower(),
            refresh=True
        )
        
        return {
            "status": "success",
            "message": f"City '{city_name}' successfully evicted",
            "result": result['result']
        }
    except NotFoundError:
        raise HTTPException(status_code=404, detail=f"City '{city_name}' not found")
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error deleting city '{city_name}': {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/metrics")
async def get_metrics():
    """Custom instrumentation endpoint capturing application-level state metrics"""
    try:
        if es_client and es_client.ping():
            count_result = es_client.count(index="cities")
            cluster_health = es_client.cluster.health()
            node_stats = es_client.nodes.stats(metric="jvm,process")
            
            return {
                "cities_indexed": count_result.get('count', 0),
                "cluster_status": cluster_health.get("status", "unknown"),
                "connection_healthy": True,
                "nodes": len(node_stats.get('nodes', {})),
                "cluster_name": cluster_health.get("cluster_name", "unknown")
            }
        else:
            return {
                "cities_indexed": 0,
                "cluster_status": "red",
                "connection_healthy": False,
                "error": "Elasticsearch context unreachable"
            }
    except Exception as e:
        logger.error(f"Error gathering telemetry metrics: {e}")
        return {
            "error": str(e),
            "cities_indexed": 0,
            "cluster_status": "error",
            "connection_healthy": False
        }
