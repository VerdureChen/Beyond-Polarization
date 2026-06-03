sleep 3h
# wait
RENDERED=$(bash "$(dirname "$0")/_render_yaml.sh" "${PROJECT_ROOT}/examples/train_multi/gemini-30wmore/qwen3_full_sft_14B_new_think_gemini30wmore.yaml")
mkdir -p "${LOG_DIR:-log_multi}"
accelerate launch \
--config_file examples/accelerate/deepspeed_zero2.yaml \
src/train.py "$RENDERED" > "${LOG_DIR:-log_multi}/qwen3_full_think_geminimore_14B.log" 2>&1
