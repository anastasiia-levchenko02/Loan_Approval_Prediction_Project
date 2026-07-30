package com.loanapp.explain;

import weka.classifiers.Classifier;
import weka.classifiers.Evaluation;
import weka.core.Instances;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

/**
 * "Глобальная" объяснимость: какие признаки вообще важны для модели.
 *
 * В Python-версии проекта для этого используется библиотека SHAP.
 * В Java нет готовой библиотеки SHAP, поэтому применяем классический,
 * модельно-независимый метод — permutation importance ("важность через
 * перемешивание"):
 *
 *   1. Меряем качество модели (ROC-AUC) на исходном тестовом наборе — это baseline.
 *   2. Берём один признак и случайно перемешиваем его значения между строками
 *      (остальные признаки не трогаем). Так мы "ломаем" связь этого признака
 *      с реальным исходом, но сохраняем его статистическое распределение.
 *   3. Снова меряем качество. Если оно упало сильно — признак был важен.
 *      Если почти не изменилось — модель на него почти не полагается.
 *
 * Идея очень близка к тому, что показывает SHAP summary plot, только проще
 * математически (SHAP использует теорию кооперативных игр и учитывает
 * взаимодействия признаков более аккуратно).
 */
public final class FeatureImportance {

    private FeatureImportance() {
    }

    public record Importance(String featureName, double aucDrop) {
    }

    public static List<Importance> compute(Classifier trainedModel, Instances train, Instances test, long seed) throws Exception {
        int classIndex = test.classIndex();
        int approvedIndex = test.classAttribute().indexOfValue("Y");

        double baselineAuc = areaUnderRocApproved(trainedModel, train, test, approvedIndex);

        List<Importance> result = new ArrayList<>();
        for (int attIndex = 0; attIndex < test.numAttributes(); attIndex++) {
            if (attIndex == classIndex) {
                continue;
            }
            Instances permuted = permuteAttribute(test, attIndex, seed);
            double permutedAuc = areaUnderRocApproved(trainedModel, train, permuted, approvedIndex);
            double drop = baselineAuc - permutedAuc;
            result.add(new Importance(test.attribute(attIndex).name(), drop));
        }

        result.sort((a, b) -> Double.compare(b.aucDrop(), a.aucDrop()));
        return result;
    }

    private static Instances permuteAttribute(Instances source, int attIndex, long seed) {
        Instances copy = new Instances(source);
        List<Double> values = new ArrayList<>(copy.numInstances());
        for (int i = 0; i < copy.numInstances(); i++) {
            values.add(copy.instance(i).value(attIndex));
        }
        java.util.Collections.shuffle(values, new Random(seed));
        for (int i = 0; i < copy.numInstances(); i++) {
            copy.instance(i).setValue(attIndex, values.get(i));
        }
        return copy;
    }

    private static double areaUnderRocApproved(Classifier model, Instances train, Instances data, int approvedIndex) throws Exception {
        Evaluation evaluation = new Evaluation(train);
        evaluation.evaluateModel(model, data);
        double auc = evaluation.areaUnderROC(approvedIndex);
        return Double.isNaN(auc) ? 0.0 : auc;
    }

    public static void print(List<Importance> importances) {
        System.out.println("Важность признаков (падение ROC-AUC при перемешивании; чем больше — тем важнее):");
        for (Importance imp : importances) {
            int barLength = (int) Math.round(Math.max(0, imp.aucDrop()) * 200);
            String bar = "#".repeat(Math.min(barLength, 50));
            System.out.printf("  %-20s %6.4f  %s%n", imp.featureName(), imp.aucDrop(), bar);
        }
    }
}
