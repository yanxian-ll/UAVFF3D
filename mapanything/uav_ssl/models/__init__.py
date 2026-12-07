"""Point encoder wrappers and heads for UAV SSL."""

from mapanything.uav_ssl.models.ema import EMATeacher
from mapanything.uav_ssl.models.heads import ProjectionHead, PrototypeHead
from mapanything.uav_ssl.models.ptv3_wrapper import (
    PointEncoderWrapper,
    UAVSSLPTv3Wrapper,
)

__all__ = ["EMATeacher", "PointEncoderWrapper", "ProjectionHead", "PrototypeHead", "UAVSSLPTv3Wrapper"]
