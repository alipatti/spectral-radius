"""Latent Opinion Covariance From Repeated Cross-Sectional Surveys."""

import jax

jax.config.update("jax_enable_x64", True)

if jax.config.jax_compilation_cache_dir is None:
    jax.config.update("jax_compilation_cache_dir", ".jax-cache")

jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
