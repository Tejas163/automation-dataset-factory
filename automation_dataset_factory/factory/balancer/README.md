# Balancer

Dataset balancing engine that adjusts class distributions across configurable dimensions. Ensures the generated SFT dataset has a balanced representation across domains, difficulty levels, task families, and backends to prevent model bias toward overrepresented categories.

## Major Classes

- **BalancerConfig**: Configuration for target distribution strategy, max samples per class ratio, min samples per class, and oversample/undersample flags
- **BalancerEngine**: Core balancing logic that groups records by dimension keys, undersamples overrepresented classes, and oversamples underrepresented classes to achieve uniform or target distributions
- **BalanceResult**: Dataclass holding balanced records, original and balanced counts, and dropped/duplicated counters

## Extension Points

- Add new dimensions by extending the _get_field mapping in BalancerEngine
- Custom target distributions can be implemented by subclassing BalancerEngine

## Design Notes

- Supports multi-dimensional balancing via composite keys joined by "___"
- Uses random sampling for undersampling and random choice with replacement for oversampling
- Shuffles records after balancing to avoid ordering bias
