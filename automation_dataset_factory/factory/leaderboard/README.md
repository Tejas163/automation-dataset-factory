# Leaderboard

Model leaderboard for ranking and comparing language model performance across workflow-related tasks. Provides weighted scoring across 9 backend categories with model registration, score submission, ranking computation, and visualization.

## Major Classes

- **ModelLeaderboard**: Main class managing model entries and score submissions, computing rankings with weighted aggregation
- **LeaderboardConfig**: Configuration for backend weights, scoring metrics, ranking method, and data persistence
- **ModelEntry**: Dataclass for registered model metadata (name, version, description, created_at)
- **ScoreEntry**: Dataclass for per-backend-per-metric score submissions
- **ModelRankings**: Computed rankings with per-backend scores and overall weighted scores
- **BackendWeight**: Dataclass for configurable backend importance in overall scoring
- **ModelNotFoundError**, **DuplicateModelError**: Custom exceptions

## Extension Points

- New backends for leaderboard scoring can be added by extending the backends list
- Custom ranking methods can be implemented by extending ModelLeaderboard._compute_rankings

## Design Notes

- Supports 9 backend categories: UiPath, AutomationAnywhere, BluePrism, Selenium, Playwright, Cypress, Appium, RobotFramework, Custom
- Overall score is computed as a weighted sum across backends
- Rankings support tie-breaking by individual backend scores
- Data is persisted in a SQLite database for cross-session tracking
