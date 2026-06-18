# Coding Rules & Guidelines Index

Welcome to the **CFD Project Optimizer** coding guidelines. This documentation is organized into modular files to help keep the code clean, robust, and maintainable.

Please read and follow these guidelines when writing code or contributing to the project.

---

## 📌 Coding Rule Modules

### 🐍 [Python Coding Rules](file:///home/arturobaltanas/University/CFD_lab/Project_Optimizer/cfd-project-groupf/docs/coding_rules/python_rules.md)
Guidelines for Python codebase style, naming conventions, type hinting, and formatter configurations.
* **Key Topics:** PEP 8, Type Hinting, Docstrings (NumPy style), Linters/Formatters.

### 🌿 [Git & Workflow Rules](file:///home/arturobaltanas/University/CFD_lab/Project_Optimizer/cfd-project-groupf/docs/coding_rules/git_rules.md)
Guidelines for clean repository maintenance, committing, and branching.
* **Key Topics:** Conventional Commits, Branch Naming, Submodule Management.

### 🧪 [Testing & Validation Rules](file:///home/arturobaltanas/University/CFD_lab/Project_Optimizer/cfd-project-groupf/docs/coding_rules/testing_rules.md)
Procedures for writing tests and validating physical optimization algorithms.
* **Key Topics:** PyTest, Unit vs. Integration, Mocking CFD outputs.


---

## 🤝 Code Review Checklist
Before creating a Merge Request, make sure you verify:
1. All Python tests pass via `pytest`.
2. Python style is formatted automatically using your local formatter.
3. No float comparisons are done using `==`.
4. Git commit messages follow the Conventional Commits format.
5. All new functions are documented with NumPy-style docstrings and explicit type hints.
