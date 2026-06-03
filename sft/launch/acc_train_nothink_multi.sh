# sleep 4h
# wait
RENDERED=$(bash "$(dirname "$0")/_render_yaml.sh" "${PROJECT_ROOT}/examples/train_multi/30w-multitag-nothink/qwen3_14B_nothink_moretag_notoken.yaml")
mkdir -p "${LOG_DIR:-log_multi}"
accelerate launch \
--config_file examples/accelerate/deepspeed_zero2.yaml \
src/train.py "$RENDERED" > "${LOG_DIR:-log_multi}/qwen3_full_nothink_moretag_14B_true.log" 2>&1
