package com.loanapp;

import com.loanapp.data.DataLoader;
import com.loanapp.data.Preprocessor;
import com.loanapp.eval.ModelEvaluator;
import com.loanapp.explain.FeatureImportance;
import com.loanapp.explain.PredictionExplainer;
import com.loanapp.model.ModelFactory;
import weka.classifiers.Classifier;
import weka.classifiers.trees.J48;
import weka.core.DenseInstance;
import weka.core.Instance;
import weka.core.Instances;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Scanner;


public class Main {

    private static final String DATA_PATH = "data/loan_data_set.csv";

    public static void main(String[] args) throws Exception {
        System.out.println("=== Loan Approval Prediction (Java + Weka) ===");
        System.out.println();

        // Крок 1-2: загрузка, очистка, розбиття
        Instances data = DataLoader.loadAndClean(DATA_PATH);
        DataLoader.printSummary(data);
        Preprocessor.Split split = Preprocessor.stratifiedSplit(data, 5, 42);
        System.out.println("Train: " + split.train.numInstances() + " строк, Test: " + split.test.numInstances() + " строк");

        // Крок 3: навчання моделей
        Map<String, Classifier> models = ModelFactory.buildModels();
        for (Classifier model : models.values()) {
            ModelFactory.train(model, split.train);
        }

        // Крок 4: оцінка та порівняння
        List<ModelEvaluator.Metrics> allMetrics = new ArrayList<>();
        for (Map.Entry<String, Classifier> entry : models.entrySet()) {
            allMetrics.add(ModelEvaluator.evaluate(entry.getKey(), entry.getValue(), split.train, split.test));
        }
        ModelEvaluator.printComparisonTable(allMetrics);

        // Крок 5: reasonable  для Random Forest
        Classifier randomForest = models.get("Random Forest");
        System.out.println("--- Feature importance: Random Forest ---");
        FeatureImportance.print(FeatureImportance.compute(randomForest, split.train, split.test, 1));
        System.out.println();

        interactiveMenu(models, split, data);
    }

    private static void interactiveMenu(Map<String, Classifier> models, Preprocessor.Split split, Instances header) throws Exception {
        Scanner scanner = new Scanner(System.in);
        while (true) {
            System.out.println();
            System.out.println("Меню:");
            System.out.println("  1 - Показати таблицю порівняння моделей ще раз");
            System.out.println("  2 - Показати важливість ознак (feature importance) для моделі");
            System.out.println("  3 - Показати правила Decision Tree (J48) текстом);
            System.out.println("  4 - Ввести нову заявку та отримати рішення з поясненням");
            System.out.println("  0 - Вихід");
            System.out.print("Вибір: ");
            String choice = scanner.nextLine().trim();

            switch (choice) {
                case "1" -> {
                    List<ModelEvaluator.Metrics> allMetrics = new ArrayList<>();
                    for (var e : models.entrySet()) {
                        allMetrics.add(ModelEvaluator.evaluate(e.getKey(), e.getValue(), split.train, split.test));
                    }
                    ModelEvaluator.printComparisonTable(allMetrics);
                }
                case "2" -> {
                    Classifier chosen = pickModel(scanner, models);
                    FeatureImportance.print(FeatureImportance.compute(chosen, split.train, split.test, 1));
                }
                case "3" -> {
                    Classifier tree = models.get("Decision Tree (J48)");
                    System.out.println(((J48) tree).toString());
                }
                case "4" -> {
                    Classifier chosen = pickModel(scanner, models);
                    Instance applicant = readApplicantFromConsole(scanner, header);
                    double[] distribution = chosen.distributionForInstance(applicant);
                    int approvedIndex = header.classAttribute().indexOfValue("Y");
                    System.out.println();
                    System.out.printf("Прогноз: %s (імовірність схвалення: %.1f%%)%n",
                            distribution[approvedIndex] >= 0.5 ? "ПОДІБРАТИ" : "ВІДМОВИТИ",
                            distribution[approvedIndex] * 100);
                    System.out.println();
                    PredictionExplainer.print(PredictionExplainer.explain(chosen, split.train, applicant));
                }
                case "0" -> {
                    System.out.println("Бувай!");
                    return;
                }
                default -> System.out.println("Не зрозумів вибір, спробуйте ще раз.");
            }
        }
    }

    private static Classifier pickModel(Scanner scanner, Map<String, Classifier> models) {
        List<String> names = new ArrayList<>(models.keySet());
        System.out.println("Оберіть модель:");
        for (int i = 0; i < names.size(); i++) {
            System.out.println("  " + (i + 1) + " - " + names.get(i));
        }
        System.out.print("Номер: ");
        int idx = Integer.parseInt(scanner.nextLine().trim()) - 1;
        return models.get(names.get(idx));
    }

    /** Йuestionnaire */
    private static Instance readApplicantFromConsole(Scanner scanner, Instances header) {
        Instance instance = new DenseInstance(header.numAttributes());
        instance.setDataset(header);

        int classIndex = header.classIndex();
        for (int i = 0; i < header.numAttributes(); i++) {
            if (i == classIndex) continue;
            weka.core.Attribute attribute = header.attribute(i);

            if (attribute.isNominal()) {
                List<String> options = new ArrayList<>();
                for (int v = 0; v < attribute.numValues(); v++) {
                    options.add(attribute.value(v));
                }
                String value;
                while (true) {
                    System.out.print(attribute.name() + " " + options + ": ");
                    value = scanner.nextLine().trim();
                    if (options.contains(value)) break;
                    System.out.println("Потрібно ввести одне із значень: " + options);
                }
                instance.setValue(attribute, value);
            } else {
                System.out.print(attribute.name() + " (число): ");
                double value = Double.parseDouble(scanner.nextLine().trim());
                instance.setValue(attribute, value);
            }
        }
        return instance;
    }
}
