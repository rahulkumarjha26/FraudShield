from pydantic import BaseModel, Field
from typing import List, Optional

class TransactionData(BaseModel):
    amount: float = Field(..., description="Transaction amount in USD")
    merchant_category: str = Field(..., description="Category of the merchant")
    card_type: str = Field(..., description="Type of credit card")
    is_international: bool = Field(..., description="Whether transaction is international")
    is_online: bool = Field(..., description="Whether transaction is online")
    hour_of_day: int = Field(..., ge=0, le=23, description="Hour of the day 0-23")
    day_of_week: int = Field(..., ge=0, le=6, description="Day of the week 0-6")
    customer_age: int = Field(..., ge=18, le=120, description="Age of the customer")
    distance_from_home: float = Field(..., description="Distance from home in km")
    transactions_last_hour: int = Field(..., description="Number of transactions in the last hour")
    avg_amount_last_24h: float = Field(..., description="Average transaction amount in last 24 hours")

    class Config:
        json_schema_extra = {
            "example": {
                "amount": 120.50,
                "merchant_category": "restaurant",
                "card_type": "Visa",
                "is_international": False,
                "is_online": False,
                "hour_of_day": 19,
                "day_of_week": 4,
                "customer_age": 35,
                "distance_from_home": 12.5,
                "transactions_last_hour": 1,
                "avg_amount_last_24h": 85.0
            }
        }

class RiskFactor(BaseModel):
    factor: str
    contribution: float
    description: str

class PredictionResponse(BaseModel):
    transaction_id: str
    is_fraud: bool
    fraud_probability: float
    risk_level: str
    risk_factors: List[RiskFactor] = []
    recommended_action: str
    processing_time_ms: float

class BatchPredictionResponse(BaseModel):
    predictions: List[PredictionResponse]
