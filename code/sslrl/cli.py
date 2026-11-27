from __future__ import annotations

import argparse
from pathlib import Path



RAINBOW_FAMILY = {
    "rainbow",
    "rainbow_ssl",
    "rad_rainbow",
    "curl_rainbow",
    "curl_rainbow_a1_cutout",
    "curl_rainbow_a2_intensity",
    "curl_rainbow_a3_cutout_intensity",
    "curl_rainbow_a4_cutout_shift",
    "curl_rainbow_a5_intensity_shift",
    "atc_rainbow",
    "barlow_twins_rainbow",
    "vicreg_rainbow",
    "rnd_rainbow",
    "rainbow_coverage",
}

DRQ_FAMILY = {"drq"}
SAC_FAMILY = {
    "sac",
    "sac_images",
    "rnd_sac",
    "sacae",
    "rad_sac",
    "curl_sac",
    "spr_dmc",
    "atc_sac",
    "barlow_twins_sac",
    "vicreg_sac",
    "bbf_sac",
    "playvirtual_sac",
    "reward_pred_sac",
    "next_state_pred_sac",
    "drq_sac",
}
SPR_FAMILY = {"spr"}
PLAYVIRTUAL_FAMILY = {"playvirtual"}
ATC_FAMILY = {"atc"}
BBF_FAMILY = {"bbf"}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="SSL-RL unified runner")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML configuration file")
    args = parser.parse_args(argv)

    from sslrl.config import build_args, load_config

    config_path = Path(args.config)
    config = load_config(config_path)
    algo_name = config.get("algorithm", {}).get("name", "").lower()
    args_namespace = build_args(config)

    if algo_name.startswith("procgen_"):
        from sslrl.training.procgen import train as train_procgen

        train_procgen(args_namespace)
        return

    if algo_name in RAINBOW_FAMILY or algo_name.startswith("rnd_rainbow"):
        from sslrl.training.rainbow import train as train_rainbow

        train_rainbow(args_namespace)
        return

    if algo_name in DRQ_FAMILY:
        from sslrl.training.drq import train as train_drq

        train_drq(args_namespace)
        return

    if algo_name in SAC_FAMILY:
        from sslrl.training.sac import train as train_sac

        train_sac(args_namespace)
        return

    if algo_name in SPR_FAMILY:
        from sslrl.training.spr import train as train_spr

        train_spr(args_namespace)
        return

    if algo_name in PLAYVIRTUAL_FAMILY:
        from sslrl.training.playvirtual import train as train_playvirtual

        train_playvirtual(args_namespace)
        return

    if algo_name in ATC_FAMILY:
        from sslrl.training.atc import train as train_atc

        train_atc(args_namespace)
        return

    if algo_name in BBF_FAMILY:
        from sslrl.training.bbf import train as train_bbf

        train_bbf(args_namespace)
        return

    raise ValueError(f"Unsupported algorithm '{algo_name}' in configuration")


if __name__ == "__main__":
    main()
