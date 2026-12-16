import os
from uavswarm_base import UAVSwarmBaseExperiment

class Exp(UAVSwarmBaseExperiment):
    def __init__(self):
        super().__init__()
        self.exp_name = "aerotrack"
        self.base_network_gflops = 28.24
        self.full_network_gflops = 36.04
        self.p3_only_gflops = 13.46
        self.decision_gate_min_confidence = 0.75
        self.decision_gate_max_area = 1005.0
        self.decision_gate_uncertainty_lower = 0.25
        self.decision_gate_uncertainty_upper = 0.30
        self.empty_sky_threshold = 0.20
        self.early_exit_layer = "dark3"

    def get_model(self):
        from aerotrack.models.yolo_pafpn import YOLOPAFPN
        from aerotrack.models.yolo_head import YOLOXHead
        from aerotrack.models.yolox import YOLOX
        
        if getattr(self, "model", None) is None:
            in_channels = [256, 512, 1024]
            backbone = YOLOPAFPN(
                depth=self.depth, 
                width=self.width, 
                in_channels=in_channels, 
                act="silu",
                enable_eca=True, 
                enable_str=True
            )
            head = YOLOXHead(
                num_classes=self.num_classes, 
                width=self.width, 
                in_channels=in_channels,
                act="silu"
            )
            
            self.model = YOLOX(
                backbone=backbone,
                head=head,
                decision_gate_min_confidence=self.decision_gate_min_confidence,
                decision_gate_max_area=self.decision_gate_max_area,
                decision_gate_uncertainty_lower=self.decision_gate_uncertainty_lower,
                decision_gate_uncertainty_upper=self.decision_gate_uncertainty_upper,
                empty_sky_threshold=self.empty_sky_threshold,
                early_exit_layer=self.early_exit_layer,
                early_exit_enabled = getattr(self, "early_exit_enabled", False),
            )
        
        self.model.apply(self.configure_batch_normalization)
        self.model.head.initialize_biases(1e-2)
        
        return self.model