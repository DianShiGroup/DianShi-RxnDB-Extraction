"""User-facing commands. Load .env before initializing pipeline configuration."""

import argparse
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import shutil
import sys

from dotenv import load_dotenv

from .paths import REPO_ROOT


def load_environment():
    # Existing shell variables win. Values such as API keys are read as literals.
    load_dotenv(REPO_ROOT / ".env", override=False, interpolate=False)


def extract():
    load_environment()
    from .core.pipeline import main
    return main()


def batch():
    load_environment()
    from .core.batch import main
    return main()


def check():
    """Check local prerequisites without making model-service requests."""
    parser = argparse.ArgumentParser(description=check.__doc__)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/default.json")
    parser.add_argument("--parsing-only", action="store_true", help="Check only document-parsing prerequisites.")
    args = parser.parse_args()
    load_environment()
    from .core.config import PipelineConfig
    try:
        config = PipelineConfig(args.config)
    except (OSError, ValueError) as error:
        print(f"[FAIL] Configuration: {error}")
        return 1

    failures = []

    def report(ok, label, fix=""):
        print(f"[{'OK' if ok else 'FAIL'}] {label}" + (f" — {fix}" if not ok and fix else ""))
        if not ok:
            failures.append(label)

    report((3, 10) <= sys.version_info[:2] < (3, 13), "Python 3.10–3.12 (3.11 recommended)")
    dependencies = ["lxml", "transformers"]
    if not args.parsing_only:
        dependencies += ["openai", "httpx", "rdkit", "rxnmapper", "torch"]
    for dependency in dependencies:
        try:
            installed = version(dependency)
        except PackageNotFoundError:
            report(False, dependency, "Run bash scripts/setup.sh")
        else:
            report(True, f"{dependency} {installed}")
    resources = [REPO_ROOT / "dtds", REPO_ROOT / "entities",
                 Path(__file__).parent / "tokenization/tokenizer.json",
                 Path(__file__).parent / "tokenization/tokenizer_config.json"]
    if not args.parsing_only:
        resources += [REPO_ROOT / "prompts" / name for name in (
            "extract_experimental_records.txt", "extract_reaction_fields.txt",
            "review_reaction_fields.txt", "extract_procedure_references.txt",
            "extract_general_procedures.txt", "match_general_procedures.txt",
            "fuse_referenced_procedures.txt", "generate_chemical_synonyms.txt")]
    for resource in resources:
        report(resource.exists(), f"Resource: {resource.relative_to(REPO_ROOT)}")
    if not args.parsing_only:
        for setting, variable in (("distill.base_url", "DIANSHI_LLM_BASE_URL"),
                                  ("distill.api_key", "DIANSHI_LLM_API_KEY"),
                                  ("distill.model", "DIANSHI_LLM_MODEL")):
            value = str(config.get(setting, ""))
            ok = bool(value) and not any(word in value.lower() for word in (
                "your-provider", "your-model", "replace-with", "example.com", "example/v1"))
            # Never print credential values.
            report(ok, variable, "Edit .env in the repository root")
        report(shutil.which("java") is not None, "Java", "Install Java 8 or newer for OPSIN")
        report(Path(config.get("paths.opsin_jar")).is_file(), "OPSIN JAR", "Run python scripts/download_opsin.py")
        print("[INFO] Optional image-derived structures: one <patent-id>.json per patent in DIANSHI_IDT_DIR.")
    print("\nLocal checks passed." if not failures else f"\nFix the {len(failures)} item(s) above and run dianshi-check again.")
    return int(bool(failures))

