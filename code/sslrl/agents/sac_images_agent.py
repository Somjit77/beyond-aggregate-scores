from sslrl.agents.pixel_sac_agent import PixelSacAgent


class SACImagesAgent(PixelSacAgent):
    """Pixel SAC baseline without additional representation losses."""

    def __init__(self, *args, data_augs="", use_decoder=False, **kwargs):
        super().__init__(*args, data_augs=data_augs, use_decoder=use_decoder, **kwargs)
