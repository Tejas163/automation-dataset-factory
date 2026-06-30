# Hard Examples

Hard example mining for identifying challenging workflow generation cases from evaluation failures. Analyzes model errors to find patterns where the model consistently fails, enabling targeted data augmentation and regeneration.

## Major Classes

- **HardExampleMiner**: Main class that analyzes evaluation results, categorizes errors, identifies hard examples by difficulty, diversity, and frequency, and returns prioritized lists for regeneration
- **MiningConfig**: Configuration for difficulty thresholds, diversity targets, mining strategies (error_rate, diversity, coverage), and maximum examples per category
- **HardExample**: Dataclass holding the example record, error analysis, difficulty score, failure frequency, and priority rank

## Extension Points

- New mining strategies can be added by extending the strategy dispatch in HardExampleMiner._mine_by_strategy
- Custom difficulty scoring can be implemented by subclassing HardExampleMiner

## Design Notes

- Mines hard examples by error frequency, difficulty level, and diversity of categories
- Prioritizes examples that cover multiple error dimensions for efficient regeneration
- Outputs feed directly into the regeneration pipeline for targeted data improvement
