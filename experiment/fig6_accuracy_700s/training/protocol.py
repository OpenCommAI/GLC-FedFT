"""Predefined common local training settings and immutable per-method radio schedules."""

METHODS = ("PDD", "DU-PDD", "MDU-PDD")
PLANS = {"PDD": "original_pdd.npz", "DU-PDD": "original_plan.npz", "MDU-PDD": "original_mdu.npz"}
ROUNDS_BY_METHOD = {"PDD": 207, "DU-PDD": 200, "MDU-PDD": 229}
POLICY_DIGESTS = {
    "original_pdd.npz": "72d940f6c67e746f4e85681f52c1dcbb05b5286fd183b065b38fd9faf73e2e9d",
    "original_plan.npz": "28d013fabf63cc9f119d1cd4e8ca797dac24037f40026ad4239bf1f1f7d6f461",
    "original_mdu.npz": "f978f0fbcadfabdf1532d6b31b3090aa02576fb969ce002ab92896a0176fcf18",
}
TUNING = dict(protocol="fig6_original_local40_flip05_fc45_adaptive_v1", local_enhanced_weight=0.40,
              local_hflip_probability=0.05, local_dropout_fc=0.45,
              augmentation_scope="per-round 5% horizontal flip of local training samples before enhancement, no crop or test transforms")
TIME_LIMIT = 700
THRESHOLDS = (54, 56, 57, 57.5, 58, 58.5, 59, 59.5, 60)

