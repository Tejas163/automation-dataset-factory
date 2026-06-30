# Flywheel

Iterative model improvement flywheel pipeline that cycles through generation, training, evaluation, error analysis, hard example mining, and regeneration. Implements a continuous improvement loop where each cycle produces better data and models.

## Major Classes

- **FlywheelPipeline**: Main orchestrator coordinating 8 stages: generate, train, evaluate, analyze_errors, mine_hard, regenerate, update_leaderboard, generate_report
- **FlywheelConfig**: Configuration for number of cycles, per-stage configs, stop conditions (convergence threshold, max cycles), and checkpointing
- **FlywheelCycle**: Dataclass representing a single cycle with cycle number, generation id, model path, evaluation score, and artifact paths

## Extension Points

- New stages can be added to the flywheel by extending FlywheelPipeline.stages
- Custom stop conditions can be implemented by extending FlywheelPipeline._should_stop

## Design Notes

- The flywheel orchestrates 8 pipeline stages in sequence across multiple cycles
- Uses the full pipeline: SynthesisEngine → TrainingOrchestrator → ModelEvaluator → ErrorAnalysisEngine → HardExampleMiner → RegenerationEngine → Leaderboard → ReportGenerator
- Convergence is measured by evaluation score improvement rates
- Checkpointing is built in to support resume after interruption at any cycle
