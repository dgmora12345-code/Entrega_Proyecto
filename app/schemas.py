from pydantic import BaseModel


class MaintenanceInput(BaseModel):
    Type: str
    Air_temperature_K: float
    Process_temperature_K: float
    Rotational_speed_rpm: int
    Torque_Nm: float
    Tool_wear_min: int
    turno: str
    horas_operacion_dia: float
    porcentaje_utilizacion: float
    dias_desde_ultimo_mantenimiento: int
    mantenimientos_previos: int
    tipo_mantenimiento: str
    vibracion_mm_s: float
    nivel_aceite: float
    ruido_db: float