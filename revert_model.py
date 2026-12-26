import sys

from src.checkpoint_io import copy_weights


def revert():
    backup_path = "checkpoints/emnist_model_backup.pth"
    model_path = "checkpoints/emnist_model.pth"
    try:
        copy_weights(backup_path, model_path)
    except Exception as exc:
        print(f"[Revert Error] 无法从 {backup_path} 恢复权重: {exc}", file=sys.stderr)
        return 1
    print(f"[Revert Success] 已用 {backup_path} 恢复 {model_path}")
    return 0


if __name__ == "__main__":
    sys.exit(revert())
