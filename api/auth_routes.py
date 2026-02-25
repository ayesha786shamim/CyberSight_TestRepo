"""Auth routes: login (doctor and administrator), set-password (invite flow)."""
import logging

from fastapi import APIRouter, HTTPException, status

from .schemas import (
    LoginRequest,
    LoginResponse,
    SetPasswordRequest,
    ValidateSetPasswordTokenRequest,
    ValidateSetPasswordTokenResponse,
    ForgotPasswordRequest,
)
from services.auth_service import authenticate_user, get_user_by_email
from services.password_set_service import get_doctor_id_for_token, consume_token_and_set_password, create_set_password_token
from utils.jwt_utils import create_access_token
from config import settings

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/auth", tags=["Auth"])


@router.post(
    "/login",
    response_model=LoginResponse,
    summary="Login (Doctor or Administrator)",
    description="Authenticate with email and password. Returns user info and JWT.",
)
def login(body: LoginRequest):
    """
    Verify credentials against Doctors table (password_hash) and UserRoles/Roles.
    Inactive users (is_active=0) are rejected. Administrator role returns role='admin'.
    """
    try:
        user = authenticate_user(body.email.strip(), body.password)
    except Exception as e:
        logger.exception("Login: database or auth error")
        err_msg = str(e).lower()
        # User-friendly message for database connection issues (timeout, firewall, etc.)
        if "timeout" in err_msg or "operationalerror" in err_msg or "connection" in err_msg or "login timeout" in err_msg:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Cannot reach the database. Check your internet connection and that your IP is allowed in Azure SQL firewall.",
            )
        if settings.DEBUG:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Auth error: {type(e).__name__}: {e}",
            )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password, or account is inactive",
        )
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password, or account is inactive",
        )
    try:
        token = create_access_token(
            email=user["email"],
            role=user["role"],
            doctor_id=user.get("doctor_id"),
        )
    except Exception as e:
        logger.exception("Login: JWT creation error")
        if settings.DEBUG:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Token error: {type(e).__name__}: {e}",
            )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Login failed",
        )
    return LoginResponse(
        name=user["name"],
        email=user["email"],
        role=user["role"],
        access_token=token,
        token_type="bearer",
    )


@router.post(
    "/validate-set-password-token",
    response_model=ValidateSetPasswordTokenResponse,
    summary="Validate set-password token",
    description="Check if token is valid and not expired. Returns valid=true and email when OK.",
)
def validate_set_password_token(body: ValidateSetPasswordTokenRequest):
    """Used by set-password page to show form or error."""
    token = (body.token or "").strip()
    result = get_doctor_id_for_token(token)
    if result:
        return ValidateSetPasswordTokenResponse(valid=True, email=result[1])
    logger.info("Set-password token validation failed: token not found or expired")
    return ValidateSetPasswordTokenResponse(valid=False)


@router.post(
    "/set-password",
    status_code=status.HTTP_200_OK,
    summary="Set password using token",
    description="Validate token, store hashed password, delete token. Token is one-time use.",
)
def set_password(body: SetPasswordRequest):
    if not body.token or not body.new_password or len(body.new_password) < 6:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Token and password (min 6 characters) are required.",
        )
    ok = consume_token_and_set_password(body.token.strip(), body.new_password)
    if not ok:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid or expired token. Request a new set-password link from your administrator.",
        )
    return {"message": "Password set successfully. You can now log in."}


@router.post(
    "/forgot-password",
    status_code=status.HTTP_200_OK,
    summary="Request set-password link (doctor only)",
    description="If a doctor exists and is active, sends set-password email. Returns appropriate message.",
)
def forgot_password(body: ForgotPasswordRequest):
    """Look up doctor by email; if found and active, create token and send email. Else return message that no account was found."""
    email = (body.email or "").strip().lower()
    if not email:
        return {"sent": False, "message": "Please enter your email address."}
    user_row = get_user_by_email(email)
    if not user_row:
        return {"sent": False, "message": "No clinician account found with that email. Contact your administrator."}
    doctor_id = int(user_row[0])
    first_name = (user_row[1] or "").strip() if user_row[1] is not None else ""
    last_name = (user_row[2] or "").strip() if user_row[2] is not None else ""
    is_active = bool(user_row[4]) if user_row[4] is not None else False
    if not is_active:
        return {"sent": False, "message": "This account is not active. Contact your administrator."}
    name = f"{first_name} {last_name}".strip() or email
    create_set_password_token(doctor_id, email, name)
    return {"sent": True, "message": "If an account exists with that email, you will receive a link to set your password."}
