from pydantic import BaseModel, Field

class UserPromt(BaseModel):
    message: str = Field(..., title='Send message', min_length=10)
