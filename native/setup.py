"""Build script for bibr-native Cython extensions with compiler-aware flags."""

from __future__ import annotations

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

EXTENSION_NAMES = (
    "_bibr_pdfium",
    "_bibr_crf",
    "_bibr_resize",
    "_bibr_gbm",
    "_bibr_tokenizer",
)


class BuildExt(build_ext):
    """Cythonize into build_temp (keeping source tree clean) and set FP flags."""

    def build_extensions(self) -> None:
        from Cython.Build import cythonize

        needs_stub = {ext.name: getattr(ext, "_needs_stub", False) for ext in self.extensions}
        self.extensions = cythonize(
            self.extensions,
            build_dir=self.build_temp,
            compiler_directives={"language_level": "3"},
        )
        msvc = self.compiler.compiler_type == "msvc"
        for ext in self.extensions:
            ext._needs_stub = needs_stub.get(ext.name, False)
            if msvc:
                ext.extra_compile_args = ["/O2", "/fp:precise"]
                ext.libraries = []
            else:
                ext.extra_compile_args = ["-O3", "-ffp-contract=off"]
                ext.libraries = ["m"]
        super().build_extensions()


setup(
    ext_modules=[
        Extension(name, [f"{name}.pyx"], depends=["setup.py"]) for name in EXTENSION_NAMES
    ],
    cmdclass={"build_ext": BuildExt},
)
