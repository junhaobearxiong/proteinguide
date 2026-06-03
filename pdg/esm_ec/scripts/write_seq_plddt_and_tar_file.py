import pickle as pkl
from pdg.esm_ec.scripts.eval_generations import load_experiment_data

# baseline_samples = load_experiment_data(
#     data_file="/data/ishan/ec_guidance/esm3_fm_sequence_recovery_nl_conditioned_guide_1.0_x1_temp_0.7_stoch_0.0_tag_True_steps_all_level_4_random_ecs_contrast_False.pkl"
# )
# baseline_samples = load_experiment_data(mask_level=mask_level, unconditional=False, natural_language_condition=False,
#     use_tag=False, x1_temp=0.7, num_steps=None, dt=None,
#     guidance_temp=1.0, step_strategy="GILLESPIE", level_str="level_4", contrast=False, stochasticity=0.0,
#     top_ecs=top_ecs, min_ecs=min_ecs)
# baseline_samples = load_experiment_data(mask_level=mask_level, unconditional=True, step_strategy="ALL", level_str="level_4", top_ecs=top_ecs, min_ecs=min_ecs)
baseline_samples = load_experiment_data(data_file="/data/ishan/ec_guidance/esm3_fm_sequence_recovery_conditional_mask_level_0.8_guide_1.0_x1_temp_0.7_stoch_0.0_tag_False_steps_gillespie_level_4_min_ecs_contrast_False.pkl")
# baseline_samples = load_experiment_data(data_file="/data/ishan/ec_guidance/esm3_fm_sequence_recovery_unconditional_guide_0.1_x1_temp_0.7_stoch_0.0_tag_True_steps_all_level_4_random_ecs_contrast_False.pkl")
# baseline_samples = load_experiment_data(data_file="/data/ishan/ec_guidance/esm3_fm_sequence_recovery_nl_conditioned_guide_1.0_x1_temp_0.7_stoch_0.0_tag_True_steps_all_level_4_random_ecs_contrast_False.pkl")
# baseline_samples = load_experiment_data(
#     data_file="/data/ishan/ec_guidance/esm3_fm_sequence_recovery_lora_guide_0.1_x1_temp_0.7_stoch_0.0_tag_False_steps_all_level_4_contrast_False_lora_f67d3kw1.pkl"
# )
# baseline_samples = load_experiment_data(data_file="/data/ishan/ec_guidance/esm3_fm_sequence_recovery_conditional_mask_level_1.0_guide_1.0_x1_temp_0.7_stoch_0.0_tag_False_steps_gillespie_level_4_contrast_False.pkl")
# baseline_samples = load_experiment_data(data_file="/data/ishan/ec_guidance/esm3_fm_sequence_recovery_nl_conditioned_guide_1.0_x1_temp_0.7_stoch_0.0_tag_True_steps_all_level_4_random_ecs_contrast_False.pkl")

# save_path = "/data/ishan/ec_guidance/lora_w4h98j8m.pkl"
save_path = "/data/ishan/ec_guidance/cond_1.0_min.pkl"

seq = baseline_samples["sequences"]
plddt = baseline_samples["plddt_median"]
ec = baseline_samples["target_ec"]

with open(save_path, "wb") as f:
    pkl.dump({"sequences": seq, "plddt_median": plddt, "target_ec": ec}, f)

print(f"Saved to {save_path}")