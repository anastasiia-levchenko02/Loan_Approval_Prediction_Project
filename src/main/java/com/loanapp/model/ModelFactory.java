package com.loanapp.model;

import weka.classifiers.Classifier;
import weka.classifiers.functions.Logistic;
import weka.classifiers.trees.J48;
import weka.classifiers.trees.RandomForest;
import weka.core.Instances;
import weka.core.Utils;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Шаг 3 пайплайна: описываем три модели, которые будем сравнивать.
 *
 * - Logistic Regression — наш baseline (простая, быстрая, легко объяснимая модель).
 * - J48 (это реализация дерева решений C4.5 в Weka — аналог DecisionTreeClassifier).
 * - RandomForest — ансамбль деревьев, обычно даёт точность выше, чем одно дерево.
 *
 * (В "чистой" Weka нет готового XGBoost — это отдельная библиотека на C++/Java-обёртке.
 * RandomForest и J48 полностью закрывают требование задания "Random Forest, XGBoost, or Decision Tree".)
 */
public final class ModelFactory {

    private ModelFactory() {
    }

    public static Map<String, Classifier> buildModels() throws Exception {
        Map<String, Classifier> models = new LinkedHashMap<>();

        Logistic logistic = new Logistic();
        models.put("Logistic Regression", logistic);

        J48 decisionTree = new J48();
        models.put("Decision Tree (J48)", decisionTree);

        RandomForest randomForest = new RandomForest();
        // "-I 100" = 100 деревьев в лесу, "-depth 0" = без ограничения глубины дерева
        randomForest.setOptions(Utils.splitOptions("-I 100 -depth 0"));
        models.put("Random Forest", randomForest);

        return models;
    }

    public static Classifier train(Classifier model, Instances trainData) throws Exception {
        model.buildClassifier(trainData);
        return model;
    }
}
