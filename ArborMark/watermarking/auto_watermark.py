




















import importlib

WATERMARK_MAPPING_NAMES={
    'STONE': 'watermarking.stone.STONE',
    'Arbormark': 'watermarking.arbormark.Arbormark',
    'KGW': 'watermarking.kgw.KGW',
    'SWEET': 'watermarking.sweet.SWEET',
    'EWD': 'watermarking.ewd.EWD',
}

def watermark_name_from_alg_name(name):
    for algorithm_name, watermark_name in WATERMARK_MAPPING_NAMES.items():
        if name == algorithm_name:
            return watermark_name
    return None

class STONEAutoWatermark:

    def __init__(self):
        raise EnvironmentError(
            "AutoWatermark is designed to be instantiated "
            "using the `AutoWatermark.load(algorithm_name, algorithm_config, transformers_config)` method."
        )

    def load(algorithm_name, transformers_config=None, *args, **kwargs):
        watermark_name = watermark_name_from_alg_name(algorithm_name)
        module_name, class_name = watermark_name.rsplit('.', 1)
        module = importlib.import_module(module_name)
        watermark_class = getattr(module, class_name)

        skipping_rule = kwargs.get('skipping_rule')
        watermark_on_pl = kwargs.get('watermark_on_pl')
        gamma = kwargs.get('gamma')
        delta = kwargs.get('delta')
        hash_key = kwargs.get('hash_key')
        prefix_length = kwargs.get('prefix_length')
        z_threshold = kwargs.get('z_threshold')
        language = kwargs.get('language')

        options = {"ablation": kwargs.get("ablation", "full")} if algorithm_name == "Arbormark" else {}
        watermark_instance = watermark_class(transformers_config, skipping_rule=skipping_rule, watermark_on_pl=watermark_on_pl, gamma=gamma, delta=delta, hash_key=hash_key, prefix_length=prefix_length, z_threshold=z_threshold, language=language, **options)
        return watermark_instance
    
class AutoWatermark:

    def __init__(self):
        raise EnvironmentError(
            "AutoWatermark is designed to be instantiated "
            "using the `AutoWatermark.load(algorithm_name, algorithm_config, transformers_config)` method."
        )

    def load(algorithm_name, transformers_config=None, *args, **kwargs):
        watermark_name = watermark_name_from_alg_name(algorithm_name)
        module_name, class_name = watermark_name.rsplit('.', 1)
        module = importlib.import_module(module_name)
        watermark_class = getattr(module, class_name)

        gamma = kwargs.get('gamma')
        delta = kwargs.get('delta')
        hash_key = kwargs.get('hash_key')
        prefix_length = kwargs.get('prefix_length')
        z_threshold = kwargs.get('z_threshold')
        f_scheme = kwargs.get('f_scheme')
        window_scheme = kwargs.get('window_scheme')
        entropy_threshold = kwargs.get('entropy_threshold')

        watermark_instance = watermark_class(transformers_config, gamma=gamma, delta=delta,
                                             hash_key=hash_key, prefix_length=prefix_length, entropy_threshold=entropy_threshold,
                                             z_threshold=z_threshold, f_scheme=f_scheme, window_scheme=window_scheme)

        return watermark_instance
