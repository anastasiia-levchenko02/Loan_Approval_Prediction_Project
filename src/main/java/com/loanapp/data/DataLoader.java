package com.loanapp.data;

import weka.core.Instances;
import weka.core.converters.CSVLoader;
import weka.filters.Filter;
import weka.filters.unsupervised.attribute.Remove;
import weka.filters.unsupervised.attribute.ReplaceMissingValues;

import java.io.File;
import java.io.IOException;

public final class DataLoader {

    private DataLoader() {
    }


    public static Instances loadAndClean(String csvPath) throws Exception {
        CSVLoader loader = new CSVLoader();

        loader.setNominalAttributes("4");
        loader.setSource(new File(csvPath));
        Instances raw = loader.getDataSet();


        Remove removeId = new Remove();
        removeId.setAttributeIndices("1");
        removeId.setInputFormat(raw);
        Instances withoutId = Filter.useFilter(raw, removeId);


        withoutId.setClassIndex(withoutId.numAttributes() - 1);


        ReplaceMissingValues fillMissing = new ReplaceMissingValues();
        fillMissing.setInputFormat(withoutId);
        Instances cleaned = Filter.useFilter(withoutId, fillMissing);
        cleaned.setClassIndex(cleaned.numAttributes() - 1);

        return cleaned;
    }

    public static void printSummary(Instances data) {
        System.out.println("Завантажено рядків: " + data.numInstances());
        System.out.println("Ознак (без цільової змінної): " + (data.numAttributes() - 1));
        System.out.println("Целевая переменная: " + data.classAttribute().name());
        System.out.print("Класи: ");
        for (int i = 0; i < data.classAttribute().numValues(); i++) {
            System.out.print(data.classAttribute().value(i) + " ");
        }
        System.out.println();
    }
}
