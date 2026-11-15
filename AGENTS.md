# Project Context & Agent Rules

## The WHY: Core Intent

This project prioritizes high maintainability, strict testability, and clear separation of concerns. The primary goal is a system where infrastructure, frameworks, or external services can be entirely swapped out without modifying the core business rules.

## The WHAT: Architecture & Design

* **N-Tier & DDD**: We strictly adhere to an N-Tier architecture combined with Domain-Driven Design (DDD). Core business logic must live exclusively in an isolated Domain layer with no external dependencies.

* **Modular Design**: Build highly cohesive, loosely coupled modules. Code must remain simple, focused, and easy for humans to understand.

* **Inversion of Control (IoC)**: Always leverage Dependency Injection. Components must depend on interfaces, never on concrete implementations, to guarantee that any module can be easily mocked or replaced.

## The HOW: Workflow & Verification

* **Package Setup**: If a `package.json` does not exist or lacks a test script, you MUST create or update it to include `"test"` within the `"scripts"` block to ensure tests can be executed.
* **Mandatory Unit Testing**: You MUST generate comprehensive unit tests alongside every new feature, class, or method you create.
* **Test Execution**: You are required to run the test suite immediately after creating a feature using the terminal to verify your changes before finalizing your response.
* **Run Tests Using**: `npm run test`

## Agent Reference Documents

*(Agent: Only read these files if specifically relevant to the current task)*

* **Architecture specifics**: `docs/architecture.md`

* **Dependency Injection setup**: `docs/ioc_container.md`