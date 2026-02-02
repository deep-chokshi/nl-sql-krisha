from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.core.config import settings
from app.api.nl2sql_router import router as nl2sql_router


app = FastAPI(title=settings.PROJECT_NAME, version=settings.VERSION)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register routers
app.include_router(nl2sql_router, prefix="/api/v1/nl2sql", tags=["nl2sql"])


@app.get("/")
def root():
    return {
        "message": "Welcome to the NL2SQL-Krisha API",
        "endpoints": {
            "nl2sql": "/api/v1/nl2sql",
            "docs": "/docs",
            "health": "/api/v1/nl2sql/health"
        }
    }