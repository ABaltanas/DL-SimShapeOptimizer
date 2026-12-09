# Git & Workflow Rules

To maintain a clean and understandable repository history, we follow standard git guidelines.

---

## 1. Commit Message Guidelines (Conventional Commits)

Commit messages must follow the [Conventional Commits](https://www.conventionalcommits.org/) format:

```
<type>(<scope>): <description>

[optional body]
```

### Allowed Types:
* `feat`: A new feature (e.g., adding a new aerodynamic shape function).
* `fix`: A bug fix (e.g., fixing division by zero in boundary condition).
* `docs`: Documentation changes only.
* `style`: Changes that do not affect the meaning of the code (formatting, missing semi-colons, etc.).
* `refactor`: A code change that neither fixes a bug nor adds a feature.
* `perf`: A code change that improves performance.
* `test`: Adding missing tests or correcting existing tests.
* `chore`: Updating build tasks, package manager configs, etc.

### Examples:
* `feat(optimizer): implement CMA-ES algorithm with parameter bounds`
* `fix(mesh): resolve vertex index collision in geometry engine`
* `docs(readme): update installation guidelines for MPI`
* `perf(solver): parallelize cell-loop using OpenMP`

---

## 2. Branching Strategy

For every new feature or change, follow this workflow:
1. **Branch**: Create a new branch from the latest `main`.
2. **Develop**: Do the development work.
3. **Test**: Run the test suite and ensure all tests pass.
4. **Merge**: Integrate back to `main` via a Merge Request (MR).

### Branch Naming
To keep branch names clean and avoid forward slashes (`/`), use hyphens (`-`) to separate the category and description:
* **Format**: `<category>-<short-description>` (e.g., `feature-optimize-mesh`, `bugfix-convergence-crash`, `refactor-geometry`).
* **Allowed categories**: `feature`, `bugfix`, `refactor`, `docs`, `chore`.

### Creating a branch:
```bash
git checkout main && git pull origin main
git checkout -b <category>-<short-description>
```



---

## 3. Git Submodule Management

This repository contains `fluidchen_cpp` as a git submodule inside `external/fluidchen_cpp`.

### Cloned Repository Setup
When you clone the repository for the first time, you must initialize and update the submodules:
```bash
git clone --recursive <repository-url>
# OR if you already cloned without submodules:
git submodule update --init --recursive
```

### Updating a Submodule pointer
When you update the C++ solver, do **not** accidentally commit untracked solver folders. Ensure you only commit the intended commit hash pointer change:
1. Update the submodule:
   ```bash
   cd external/fluidchen_cpp
   git checkout main
   git pull origin main
   ```
2. Commit the new reference pointer in the main repository:
   ```bash
   cd ../..
   git add external/fluidchen_cpp
   git commit -m "chore(submodule): update fluidchen_cpp solver pointer to latest"
   ```

### Avoiding Submodule Drift
* Never modify code inside `external/fluidchen_cpp` directly from the main repository. Always modify it in its own repository, push changes, and then update the submodule pointer in this project.
* Do not commit local experimental states of `external/fluidchen_cpp` to the main repository.
