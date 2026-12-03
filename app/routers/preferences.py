# app/routers/preferences.py
from fastapi import APIRouter, Depends

from account.auth import get_current_user
from dependencies import mongo
from schemas import UserPreferencesUpdate

router = APIRouter(prefix="/preferences", tags=["Preferences"])


@router.get("")
def get_preferences(user_id: str = Depends(get_current_user)):
    return mongo.get_user_preferences(user_id)


@router.patch("")
def update_preferences(
    body: UserPreferencesUpdate,
    user_id: str = Depends(get_current_user),
):
    updates = body.model_dump(exclude_unset=True)
    return mongo.update_user_preferences(user_id, updates)