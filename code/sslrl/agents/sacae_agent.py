from sslrl.agents.pixel_sac_agent import PixelSacAgent


class SACAEAgent(PixelSacAgent):
    """Pixel SAC with the SAC-AE reconstruction decoder."""

    def __init__(
        self,
        *args,
        data_augs="",
        use_decoder=True,
        decoder_lr=1e-3,
        decoder_update_every_n_train_steps=1,
        decoder_latent_lambda=1e-6,
        decoder_weight_lambda=1e-7,
        **kwargs,
    ):
        super().__init__(
            *args,
            data_augs=data_augs,
            use_decoder=use_decoder,
            decoder_lr=decoder_lr,
            decoder_update_every_n_train_steps=decoder_update_every_n_train_steps,
            decoder_latent_lambda=decoder_latent_lambda,
            decoder_weight_lambda=decoder_weight_lambda,
            **kwargs,
        )
