package com.loanapp.eval;

import weka.classifiers.Classifier;
import weka.classifiers.Evaluation;
import weka.core.Instances;

/**
 * Шаг 4 пайплайна: считаем метрики качества.
 *
 * Задание явно просит НЕ ограничиваться accuracy, потому что банковский датасет
 * несбалансирован (~69% одобрений / ~31% отказов). Модель, которая всегда говорит
 * "одобрить", получит accuracy ~69%, но она бесполезна — recall по отказам будет 0%.
 * Поэтому дополнительно считаем precision, recall, F1 и ROC-AUC для класса "Y" (одобрено).
 */
public final class ModelEvaluator {

    private ModelEvaluator() {
    }

    /** Результат оценки одной модели на тестовой выборке. */
    public record Metrics(
            String modelName,
            double accuracy,
            double precisionApproved,
            double recallApproved,
            double f1Approved,
            double rocAucApproved
    ) {
        public String toTableRow() {
            return String.format(
                    "%-22s | %8.1f%% | %10.3f | %7.3f | %6.3f | %7.3f",
                    modelName, accuracy, precisionApproved, recallApproved, f1Approved, rocAucApproved);
        }
    }

    public static Metrics evaluate(String modelName, Classifier trainedModel, Instances train, Instances test) throws Exception {
        Evaluation evaluation = new Evaluation(train);
        evaluation.evaluateModel(trainedModel, test);

        int approvedIndex = test.classAttribute().indexOfValue("Y");

        return new Metrics(
                modelName,
                evaluation.pctCorrect(),
                evaluation.precision(approvedIndex),
                evaluation.recall(approvedIndex),
                evaluation.fMeasure(approvedIndex),
                evaluation.areaUnderROC(approvedIndex)
        );
    }

    public static void printComparisonTable(java.util.List<Metrics> allMetrics) {
        System.out.println();
        System.out.println("Сравнение моделей (метрики для класса \"одобрено\" = Y):");
        System.out.printf("%-22s | %9s | %10s | %7s | %6s | %7s%n",
                "Модель", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC");
        System.out.println("-".repeat(80));
        for (Metrics m : allMetrics) {
            System.out.println(m.toTableRow());
        }
        System.out.println();
        System.out.println("Напоминание: Accuracy может вводить в заблуждение при дисбалансе классов.");
        System.out.println("Recall для Y показывает, какую долю реально одобренных заявок модель находит.");
        System.out.println("Precision для Y показывает, насколько можно доверять предсказанию \"одобрить\".");
    }
}
