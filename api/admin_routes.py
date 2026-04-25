"""Admin routes: CRUD for doctors (create, update, delete, temporary block). Uses Azure SQL."""
import pyodbc
from fastapi import APIRouter, Depends, HTTPException, status

from .schemas import DoctorCreate, DoctorUpdate, DoctorResponse
from .dependencies import require_admin
from services import admin_service

router = APIRouter(prefix="/admin", tags=["Admin"])


@router.get(
    "/doctors",
    response_model=list,
    summary="List all doctors",
    description="Administrator only. Returns all doctors from the database.",
)
def list_doctors(current_user: dict = Depends(require_admin)):
    doctors = admin_service.list_doctors()
    return [DoctorResponse(
        doctor_id=d["doctor_id"],
        first_name=d["first_name"],
        last_name=d["last_name"],
        name=d["name"],
        email=d["email"],
        is_active=d["is_active"],
        status=d["status"],
        created_at=d.get("created_at"),
        roles=d.get("roles"),
    ) for d in doctors]


@router.post(
    "/doctors",
    response_model=DoctorResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create doctor account",
    description="Administrator only. Creates a new doctor with hashed password and role.",
)
def create_doctor(
    body: DoctorCreate,
    current_user: dict = Depends(require_admin),
):
    try:
        doctor = admin_service.create_doctor(
            first_name=body.first_name,
            last_name=body.last_name,
            email=body.email,
            role=body.role or "Doctor",
        )
    except pyodbc.IntegrityError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="A doctor with this email already exists.",
        )
    except Exception as e:
        msg = str(e).lower()
        if "unique" in msg or "duplicate" in msg or "violation" in msg:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="A doctor with this email already exists.",
            )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to create doctor.",
        )
    return DoctorResponse(
        doctor_id=doctor["doctor_id"],
        first_name=doctor["first_name"],
        last_name=doctor["last_name"],
        name=doctor["name"],
        email=doctor["email"],
        is_active=doctor["is_active"],
        status=doctor["status"],
        created_at=doctor.get("created_at"),
        roles=doctor.get("roles"),
    )


@router.get(
    "/doctors/{doctor_id}",
    response_model=DoctorResponse,
    summary="Get one doctor",
)
def get_doctor(
    doctor_id: int,
    current_user: dict = Depends(require_admin),
):
    doctor = admin_service.get_doctor(doctor_id)
    if not doctor:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Doctor not found")
    return DoctorResponse(
        doctor_id=doctor["doctor_id"],
        first_name=doctor["first_name"],
        last_name=doctor["last_name"],
        name=doctor["name"],
        email=doctor["email"],
        is_active=doctor["is_active"],
        status=doctor["status"],
        created_at=doctor.get("created_at"),
        roles=doctor.get("roles"),
    )


@router.patch(
    "/doctors/{doctor_id}",
    response_model=DoctorResponse,
    summary="Update doctor or temporary block",
    description="Update name, email, or is_active (block/unblock). Password is not changed; doctor uses set-password link if needed.",
)
def update_doctor(
    doctor_id: int,
    body: DoctorUpdate,
    current_user: dict = Depends(require_admin),
):
    try:
        doctor = admin_service.update_doctor(
            doctor_id,
            first_name=body.first_name,
            last_name=body.last_name,
            email=body.email,
            is_active=body.is_active,
        )
    except pyodbc.IntegrityError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="A doctor with this email already exists.",
        )
    except Exception as e:
        msg = str(e).lower()
        if "unique" in msg or "duplicate" in msg or "violation" in msg:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="A doctor with this email already exists.",
            )
        raise
    if not doctor:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Doctor not found")
    return DoctorResponse(
        doctor_id=doctor["doctor_id"],
        first_name=doctor["first_name"],
        last_name=doctor["last_name"],
        name=doctor["name"],
        email=doctor["email"],
        is_active=doctor["is_active"],
        status=doctor["status"],
        created_at=doctor.get("created_at"),
        roles=doctor.get("roles"),
    )


@router.post(
    "/doctors/{doctor_id}/toggle-block",
    response_model=DoctorResponse,
    summary="Toggle block/unblock (temporary block)",
)
def toggle_block_doctor(
    doctor_id: int,
    current_user: dict = Depends(require_admin),
):
    doctor = admin_service.toggle_block_doctor(doctor_id)
    if not doctor:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Doctor not found")
    return DoctorResponse(
        doctor_id=doctor["doctor_id"],
        first_name=doctor["first_name"],
        last_name=doctor["last_name"],
        name=doctor["name"],
        email=doctor["email"],
        is_active=doctor["is_active"],
        status=doctor["status"],
        created_at=doctor.get("created_at"),
        roles=doctor.get("roles"),
    )


@router.delete(
    "/doctors/{doctor_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete doctor",
    description="Permanently delete doctor (cascades UserRoles).",
)
def delete_doctor(
    doctor_id: int,
    current_user: dict = Depends(require_admin),
):
    if not admin_service.delete_doctor(doctor_id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Doctor not found")
    return None
