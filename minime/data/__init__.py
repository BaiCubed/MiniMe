"""MiniMe Data Pipeline Subpackage (`minime.data`).

Exports unified step/episode schemas, `[0, 1000]` action normalizers, strict leak-free
chronological + user-ID splitters, and benchmark loaders (`AndroidIntent`, `FingerTip-20K`,
`PrefDiag-Bench`, and `AndroidControl` anchor replay sets).
"""

from __future__ import annotations

from minime.data.build_splits import (
    build_package_to_app_name_map,
    infer_human_app_name,
    load_full_android_intent_corpus_with_history,
    load_materialized_crossfit_dir,
    materialize_crossfit_v1_bundle,
    materialize_split_bundles,
    select_gate_15_representative_users,
    verify_screenshot_file,
)
from minime.data.loaders import (
    build_android_control_anchor_set,
    load_android_intent_eval_episodes,
    load_fingertip_episodes,
    load_prefdiag_tasks,
    load_user_profiles_csv,
    resolve_fingertip_episode_dir,
    resolve_personal_align_screenshot,
)
from minime.data.normalizer import (
    denormalize_coord,
    denormalize_to_android_intent_str,
    fast_read_image_size,
    normalize_fingertip_or_android_intent_action,
    normalize_structured_action_dict,
)
from minime.data.schema import (
    UnifiedEpisode,
    UnifiedStep,
    group_steps_into_episodes,
    read_steps_jsonl,
    write_steps_jsonl,
)
from minime.data.splits import (
    BenchmarkSplitBundle,
    CrossFitFoldSpec,
    CrossFitSplitBundle,
    DataLeakageError,
    UserChronologicalSplit,
    assert_zero_crossfit_leakage,
    assert_zero_user_leakage,
    build_crossfit_v1_splits,
    build_leak_free_benchmark_splits,
    build_temporal_windows,
    load_crossfit_v1_spec,
    sample_smoke_subset,
    sample_stratified_replay,
    split_android_intent_chronological,
    split_fingertip_chronological,
    split_history_into_train_and_val,
    split_users_for_c1_and_personalization,
    stratified_user_kfold_split,
)

__all__ = [
    "BenchmarkSplitBundle",
    "CrossFitFoldSpec",
    "CrossFitSplitBundle",
    "DataLeakageError",
    "UnifiedEpisode",
    "UnifiedStep",
    "UserChronologicalSplit",
    "assert_zero_crossfit_leakage",
    "assert_zero_user_leakage",
    "build_android_control_anchor_set",
    "build_crossfit_v1_splits",
    "build_leak_free_benchmark_splits",
    "build_package_to_app_name_map",
    "build_temporal_windows",
    "denormalize_coord",
    "denormalize_to_android_intent_str",
    "fast_read_image_size",
    "group_steps_into_episodes",
    "infer_human_app_name",
    "load_android_intent_eval_episodes",
    "load_crossfit_v1_spec",
    "load_fingertip_episodes",
    "load_full_android_intent_corpus_with_history",
    "load_materialized_crossfit_dir",
    "load_prefdiag_tasks",
    "load_user_profiles_csv",
    "materialize_crossfit_v1_bundle",
    "materialize_split_bundles",
    "normalize_fingertip_or_android_intent_action",
    "normalize_structured_action_dict",
    "read_steps_jsonl",
    "resolve_fingertip_episode_dir",
    "resolve_personal_align_screenshot",
    "sample_smoke_subset",
    "sample_stratified_replay",
    "select_gate_15_representative_users",
    "split_android_intent_chronological",
    "split_fingertip_chronological",
    "split_history_into_train_and_val",
    "split_users_for_c1_and_personalization",
    "stratified_user_kfold_split",
    "verify_screenshot_file",
    "write_steps_jsonl",
]
