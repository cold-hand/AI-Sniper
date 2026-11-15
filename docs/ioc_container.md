# Dependency Injection & IoC Guidelines

## Core Principles
Inversion of Control (IoC) is strictly enforced across all layers to ensure testability, modularity, and easy replacement of components. Components must never instantiate their own external dependencies.

## Guidelines for Agents

### 1. Interface-Driven Design
* Always code against interfaces (or abstract classes), never concrete implementations.
* When a service requires a dependency (like a repository, database connection, or external client), it must depend on an abstraction defined in the Application layer.

### 2. Constructor Injection
* Use constructor injection exclusively. Avoid property or method injection unless strictly required by a specific framework limitation.
* *Example:* `constructor(private readonly userRepository: IUserRepository) {}`

### 3. Container Registration
* All dependencies must be registered in a centralized IoC container during application bootstrap.
* **Domain Layer**: Typically requires no registration as it contains pure logic and no external dependencies.
* **Application/Infrastructure**: Concrete infrastructure classes are bound to Application-layer interfaces in the container setup.

### 4. Mocking in Tests
* Because all dependencies are injected, you MUST provide mock implementations (stubs or spies) for all dependencies when writing unit tests. Do not use real infrastructure classes in unit tests.