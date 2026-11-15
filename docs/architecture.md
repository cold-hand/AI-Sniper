# Architecture Guidelines: N-Tier & DDD

## Core Philosophy
This project utilizes a strict N-Tier architecture built around Domain-Driven Design (DDD) principles. The goal is complete separation of concerns, ensuring business logic is entirely isolated, technology-agnostic, and easily testable.

## Layer Definitions & Rules

### 1. Domain Layer (The Core)
* **Responsibility**: Contains enterprise-wide business rules, entities, value objects, and domain events.
* **Dependency Rule**: MUST NOT have any external dependencies (no frameworks, no database libraries, no HTTP clients). It only depends on itself. Highly cohesive and pure.

### 2. Application Layer (Use Cases)
* **Responsibility**: Orchestrates the execution of domain logic based on specific use cases or user interactions. Contains application services and DTOs.
* **Dependency Rule**: Depends exclusively on the Domain layer. Defines interfaces (ports) that the Infrastructure layer must implement.

### 3. Infrastructure Layer
* **Responsibility**: Provides concrete implementations for the interfaces defined in the Application layer (e.g., database repositories, third-party API clients, file system access).
* **Dependency Rule**: Depends on Application and Domain layers. This is where external frameworks, libraries, and tools live.

### 4. Presentation Layer (API/UI)
* **Responsibility**: Handles incoming requests, HTTP routing, controllers, and returning responses.
* **Dependency Rule**: Interacts only with the Application layer to trigger use cases. Must never contain business logic.

## Modularity
Keep features encapsulated within these boundaries. Avoid cross-module dependencies where possible to ensure modules remain easy to understand and maintain.