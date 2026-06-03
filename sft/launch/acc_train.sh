# sleep 1.5h
# wait
RENDERED=$(bash "$(dirname "$0")/_render_yaml.sh" "${PROJECT_ROOT}/examples/train_full/think_input/qwen3_full_sft_8B_new_thinkinput.yaml")
mkdir -p "${LOG_DIR:-log_multi}"
accelerate launch \
--config_file examples/accelerate/deepspeed_zero2.yaml \
src/train.py "$RENDERED" > "${LOG_DIR:-log_multi}/qwen3_full_8_thinkinput.log" 2>&1
