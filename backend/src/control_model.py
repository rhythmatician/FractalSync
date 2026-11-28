"""
Control signal model for orbit-based Julia parameter synthesis.

Predicts control signals (s, alpha, ω, band_gates) instead of raw c(t).
The orbit synthesizer uses these signals to generate deterministic c(t).

Supports two encoder modes:
- ``feedforward`` (default, legacy): MLP over a flattened feature window.
  Fully backward compatible with existing checkpoints and ONNX export.
- ``recurrent``: per-frame features pass through a shared frame encoder,
  then a GRU integrates temporal context across the window. This gives the
  model real state so it can react to feature *dynamics* (rising vs falling
  flux), not just window averages.
"""

import torch
import torch.nn as nn

from .model_schema import apply_named_schema, output_schema

class AudioToControlModel(nn.Module):
    """
    Neural network that predicts orbit control signals from audio features.

    Outputs:
        - s_target: Radius scaling factor [0.2, 3.0]
        - alpha: Residual amplitude [0, 1]
        - omega_scale: Angular velocity scale [0.1, 5.0]
        - band_gates: Per-band residual gates [0, 1]^k (k=6 default)

    The lobe/sub_lobe are controlled by section detection (not predicted per-frame).
    """

    def __init__(
        self,
        window_frames: int = 10,
        n_features_per_frame: int = 6,
        hidden_dims: list[int] = [128, 256, 128],
        k_bands: int = 6,
        dropout: float = 0.2,
        include_delta: bool = False,
        include_delta_delta: bool = False,
        recurrent: bool = False,
        gru_hidden_dim: int = 128,
        controls_version: str = "orbit_control",
        observe_location: bool = False,
    ):
        """
        Initialize control signal model.

        Args:
            window_frames: Number of time frames
            n_features_per_frame: Number of features per frame (6 base, +6 delta, +6 delta-delta)
            hidden_dims: List of hidden layer dimensions
            k_bands: Number of band gates (residual epicycles)
            dropout: Dropout rate
            include_delta: Include delta (velocity) features
            include_delta_delta: Include delta-delta (acceleration) features
            recurrent: Use a GRU over per-frame features instead of a flat MLP
            gru_hidden_dim: Hidden size of the GRU when ``recurrent`` is True
        """
        super().__init__()

        self.window_frames = window_frames
        self.n_features_per_frame = n_features_per_frame
        self.k_bands = k_bands
        self.include_delta = include_delta
        self.include_delta_delta = include_delta_delta
        self.recurrent = recurrent

        # Calculate input dimension based on feature configuration
        features_multiplier = 1
        if include_delta:
            features_multiplier += 1
        if include_delta_delta:
            features_multiplier += 1

        self.features_per_frame = n_features_per_frame * features_multiplier
        self.input_dim = self.features_per_frame * window_frames

        self.controls_version = controls_version
        self.location_dim = 0
        self.location_version: str | None = None
        if observe_location:
            if controls_version != "controls/2":
                raise ValueError("Player location requires ControlsV2")
            from runtime_core import player_location_schema
            self.location_version, self.location_dim = player_location_schema()
        schema_kind = {
            "controls/2": "controls_v2",
            "controls/2+tether": "controls_v2_tether",
        }.get(controls_version, "orbit_control")
        self.output_schema = output_schema(schema_kind, k_bands)
        self.output_dim = len(self.output_schema)

        if recurrent:
            # Shared per-frame encoder → GRU → heads.
            frame_encoder_layers = []
            prev_frame_dim = self.features_per_frame
            for hidden_dim in hidden_dims[:2]:
                frame_encoder_layers.extend(
                    [
                        nn.Linear(prev_frame_dim, hidden_dim),
                        nn.LayerNorm(hidden_dim),
                        nn.ReLU(),
                        nn.Dropout(dropout),
                    ]
                )
                prev_frame_dim = hidden_dim
            self.frame_encoder = nn.Sequential(*frame_encoder_layers)
            self.gru = nn.GRU(
                input_size=prev_frame_dim,
                hidden_size=gru_hidden_dim,
                num_layers=1,
                batch_first=True,
            )
            head_input_dim = gru_hidden_dim
        else:
            # Build encoder layers (legacy flat MLP)
            encoder_layers = []
            prev_dim = self.input_dim

            for hidden_dim in hidden_dims:
                encoder_layers.extend(
                    [
                        nn.Linear(prev_dim, hidden_dim),
                        nn.LayerNorm(hidden_dim),
                        nn.ReLU(),
                        nn.Dropout(dropout),
                    ]
                )
                prev_dim = hidden_dim

            self.encoder = nn.Sequential(*encoder_layers)
            head_input_dim = prev_dim

        head_input_dim += self.location_dim
        if self.controls_version == "controls/2+tether":
            self.tether_head = nn.Linear(head_input_dim, 4)
        # Control signal heads
        if self.controls_version in ("controls/2", "controls/2+tether"):
            # 13-channel ControlsV2: motion 6 + view 7. Activations match Rust parameter_ranges:
            # directionX,Y, zoom/rotation/hue/chroma/lightness/accent/harmonyShift are tanh [-1,1];
            # throttle, brake, grip, impulse are sigmoid [0,1].
            self.direction_head = nn.Sequential(
                nn.Linear(head_input_dim, 32),
                nn.ReLU(),
                nn.Linear(32, 2),
            )
            self.throttle_head = nn.Sequential(
                nn.Linear(head_input_dim, 32),
                nn.ReLU(),
                nn.Linear(32, 1),
            )
            self.brake_head = nn.Sequential(
                nn.Linear(head_input_dim, 32),
                nn.ReLU(),
                nn.Linear(32, 1),
            )
            self.grip_head = nn.Sequential(
                nn.Linear(head_input_dim, 32),
                nn.ReLU(),
                nn.Linear(32, 1),
            )
            self.impulse_head = nn.Sequential(
                nn.Linear(head_input_dim, 32),
                nn.ReLU(),
                nn.Linear(32, 1),
            )
            self.view_head = nn.Sequential(
                nn.Linear(head_input_dim, 32),
                nn.ReLU(),
                nn.Linear(32, 7),
            )
        else:
            self.s_head = nn.Sequential(
            nn.Linear(head_input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

        self.alpha_head = nn.Sequential(
            nn.Linear(head_input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),

        )

        self.omega_head = nn.Sequential(
            nn.Linear(head_input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

        self.band_gates_head = nn.Sequential(
            nn.Linear(head_input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, k_bands),

        )

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize model weights."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        """Run the encoder appropriate for this model's mode.

        Returns an encoding of shape (batch_size, head_input_dim).
        """
        if not self.recurrent:
            return self.encoder(x)

        batch_size = x.shape[0]
        frames = x.view(batch_size, self.window_frames, self.features_per_frame)
        encoded_frames = self.frame_encoder(frames)  # (B, T, F_enc)
        _, hidden = self.gru(encoded_frames)  # hidden: (1, B, H)
        return hidden.squeeze(0)

    def forward(self, x: torch.Tensor, player_location: torch.Tensor | None = None) -> torch.Tensor:
        """
        Forward pass predicting control signals.

        Args:
            x: Input features of shape (batch_size, input_dim)

        Returns:
            Control signals of shape (batch_size, output_dim)
            Format: [s_target, alpha, omega_scale, band_gate_0, ..., band_gate_k-1]
        """
        # Validate input shape
        if x.shape[1] != self.input_dim:
            raise ValueError(
                f"Expected input dim {self.input_dim}, got {x.shape[1]}. "
                f"Config: window_frames={self.window_frames}, "
                f"n_features_per_frame={self.n_features_per_frame}, "
                f"include_delta={self.include_delta}, "
                f"include_delta_delta={self.include_delta_delta}, "
                f"recurrent={self.recurrent}"
            )

        # Encode features
        encoded = self._encode(x)
        if self.location_dim:
            if player_location is None or player_location.shape != (x.shape[0], self.location_dim):
                raise ValueError("Expected one pre-action location observation per audio window")
            encoded = torch.cat((encoded, player_location), dim=1)

        if self.controls_version in ("controls/2", "controls/2+tether"):
            # 13-channel ControlsV2: directionX,Y (tanh), throttle/brake/grip/impulse (sigmoid), 7 view deltas (tanh)
            direction = self.direction_head(encoded)
            throttle = self.throttle_head(encoded)
            brake = self.brake_head(encoded)
            grip = self.grip_head(encoded)
            impulse = self.impulse_head(encoded)
            view_deltas = self.view_head(encoded)
            raw_by_name = {
                "directionX": direction[:, 0], "directionY": direction[:, 1],
                "throttle": throttle[:, 0], "brake": brake[:, 0],
                "grip": grip[:, 0], "impulse": impulse[:, 0],
                "zoomDelta": view_deltas[:, 0], "rotationDelta": view_deltas[:, 1],
                "hueDelta": view_deltas[:, 2], "chromaDelta": view_deltas[:, 3],
                "lightnessDelta": view_deltas[:, 4], "accentDelta": view_deltas[:, 5],
                "harmonyShift": view_deltas[:, 6],
            }
            if self.controls_version == "controls/2+tether":
                tether = self.tether_head(encoded)
                raw_by_name.update({
                    "tetherAimX": tether[:, 0], "tetherAimY": tether[:, 1],
                    "tetherGrip": tether[:, 2], "tetherReel": tether[:, 3],
                })
            return apply_named_schema(raw_by_name, self.output_schema)

        # Legacy orbit_control: s_target, alpha, omega_scale, band_gates
        s_raw = self.s_head(encoded)  # (batch_size, 1)
        alpha = self.alpha_head(encoded)  # (batch_size, 1)
        omega_raw = self.omega_head(encoded)  # (batch_size, 1)
        band_gates = self.band_gates_head(encoded)  # (batch_size, k_bands)

        raw_by_name = {
            "s_target": s_raw[:, 0],
            "alpha": alpha[:, 0],
            "omega_scale": omega_raw[:, 0],
        }
        raw_by_name.update(
            {f"band_gate_{index}": band_gates[:, index] for index in range(self.k_bands)}
        )
        return apply_named_schema(raw_by_name, self.output_schema)

    def get_parameter_ranges(self) -> dict[str, tuple[float, float]]:
        """
        Get expected ranges for each output parameter.

        Returns:
            Dictionary mapping parameter names to (min, max) tuples
        """
        ranges: dict[str, tuple[float, float]] = {}
        for descriptor in self.output_schema:
            if descriptor.minimum is None or descriptor.maximum is None:
                raise RuntimeError(f"{descriptor.name} has no bounded training range")
            ranges[descriptor.name] = (descriptor.minimum, descriptor.maximum)
        return ranges

    def parse_output(self, output: torch.Tensor) -> dict:
        """
        Parse model output into named control signals.

        Args:
            output: Model output tensor (batch_size, output_dim)

        Returns:
            Dictionary with keys depending on controls_version:
              controls/2 -> directionX,Y,throttle,brake,grip,impulse,view deltas
              orbit_control -> s_target, alpha, omega_scale, band_gates
        """
        if self.controls_version in ("controls/2", "controls/2+tether"):
            parsed = {
                descriptor.name: output[:, index]
                for index, descriptor in enumerate(self.output_schema)
            }
        else:
            orbit_indices = [
                index for index, descriptor in enumerate(self.output_schema)
                if descriptor.group == "orbit"
            ]
            gate_indices = [
                index for index, descriptor in enumerate(self.output_schema)
                if descriptor.group == "band_gates"
            ]
            parsed = {
                descriptor.name: output[:, index]
                for index, descriptor in enumerate(self.output_schema)
                if index in orbit_indices
            }
            parsed["band_gates"] = output[:, gate_indices]
        return parsed
