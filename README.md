# retainIQ
Customer Retention Intelligence Platform using Machine Learning

Telecom companies face significant revenue loss due to customer churn.
Identifying customers likely to leave helps businesses take preventive action.
RetainIQ uses machine learning to predict customer churn and identify key churn factors.
It prioritizes high-risk customers to help businesses focus their retention efforts.
The platform provides explainable predictions and business insights to support data-driven retention strategies.

__________________________________________________

### Python Package Setup

RetainIQ follows a `src`-based Python package structure.

The core Python package is located inside `src/retainiq/`, keeping reusable functionality separate from notebooks, tests, and application code.

**Editable Installation**

To install the project in development mode, run:

```bash
python -m pip install -e .
```

This makes the `retainiq` package importable within the active Python environment while allowing source-code changes without reinstalling the package.

**Running Tests**

RetainIQ uses pytest for automated testing.

Install pytest:

```bash
python -m pip install pytest
```

Run the test suite:

```bash
python -m pytest
```

**Package Import Example**

```python
from retainiq.preprocessing import clean_data
```

Package configuration is maintained in `pyproject.toml`.