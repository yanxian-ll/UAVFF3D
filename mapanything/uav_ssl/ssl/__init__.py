"""Self-supervised objectives for UAV SSL."""

from mapanything.uav_ssl.ssl.frame_to_canonical import weighted_frame_to_canonical_loss
from mapanything.uav_ssl.ssl.sonata_loss import prototype_cross_entropy, sinkhorn_knopp

__all__ = ["prototype_cross_entropy", "sinkhorn_knopp", "weighted_frame_to_canonical_loss"]
