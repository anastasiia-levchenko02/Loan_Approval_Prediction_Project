package com.loanapp.explain;

import weka.classifiers.Classifier;
import weka.core.DenseInstance;
import weka.core.Instance;
import weka.core.Instances;

import java.util.ArrayList;
import java.util.List;

/**
 * "Локальная" объяснимость: почему МОДЕЛЬ приняла именно ТАКОЕ решение
 * по КОНКРЕТНОЙ заявке (аналог SHAP force plot / waterfall plot для одного примера).
 *
 * Идея (упрощённая версия того, что делает SHAP):
 *   1. Строим "нейтральную" заявку-эталон, где каждый признак взят как
 *      среднее (для чисел) или самое частое значение (для категорий)
 *      по обучающей выборке — это наша точка отсчёта ("baseline").
 *   2. Смотрим, какую вероятность одобрения модель даёт этому эталону.
 *   3. Затем по очереди возвращаем реальному эталону настоящие значения
 *      признаков заявки — по одному — и смотрим, насколько каждый раз
 *      меняется вероятность одобрения.
 *   4. Изменение вероятности = "вклад" этого признака в решение по данной заявке.
 *
 * Это не математически точный SHAP (настоящий SHAP усредняет вклад признака
 * по ВСЕМ возможным порядкам добавления признаков, что дорого считать),
 * но даёт ту же интуицию и для учебного проекта полностью достаточно.
 */
public final class PredictionExplainer {

    private PredictionExplainer() {
    }

    public record Contribution(String featureName, String actualValue, double impact) {
    }

    public record Explanation(double baselineProbability, double actualProbability, List<Contribution> contributions) {
    }

    public static Explanation explain(Classifier model, Instances train, Instance actual) throws Exception {
        int classIndex = actual.classIndex();
        int approvedIndex = actual.classAttribute().indexOfValue("Y");

        Instance baseline = new DenseInstance(actual);
        baseline.setDataset(actual.dataset());
        for (int i = 0; i < train.numAttributes(); i++) {
            if (i == classIndex) continue;
            baseline.setValue(i, train.meanOrMode(i));
        }

        double baselineProb = model.distributionForInstance(baseline)[approvedIndex];
        double actualProb = model.distributionForInstance(actual)[approvedIndex];

        List<Contribution> contributions = new ArrayList<>();
        for (int i = 0; i < train.numAttributes(); i++) {
            if (i == classIndex) continue;

            Instance variant = new DenseInstance(baseline);
            variant.setDataset(actual.dataset());
            variant.setValue(i, actual.value(i));

            double variantProb = model.distributionForInstance(variant)[approvedIndex];
            double impact = variantProb - baselineProb;

            String displayValue = actual.attribute(i).isNominal()
                    ? actual.stringValue(i)
                    : String.valueOf(actual.value(i));

            contributions.add(new Contribution(actual.attribute(i).name(), displayValue, impact));
        }

        contributions.sort((a, b) -> Double.compare(Math.abs(b.impact()), Math.abs(a.impact())));
        return new Explanation(baselineProb, actualProb, contributions);
    }

    public static void print(Explanation explanation) {
        System.out.printf("Вероятность одобрения для \"среднего\" клиента (baseline): %.1f%%%n",
                explanation.baselineProbability() * 100);
        System.out.printf("Вероятность одобрения для ЭТОЙ заявки: %.1f%%%n",
                explanation.actualProbability() * 100);
        System.out.println("Вклад каждого признака в отклонение от baseline (+ повышает шанс, - понижает):");
        for (Contribution c : explanation.contributions()) {
            String sign = c.impact() >= 0 ? "+" : "";
            System.out.printf("  %-20s = %-15s  %s%.1f%%%n", c.featureName(), c.actualValue(), sign, c.impact() * 100);
        }
    }
}
