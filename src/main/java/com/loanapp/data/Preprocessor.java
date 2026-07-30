package com.loanapp.data;

import weka.core.Instances;
import weka.filters.Filter;
import weka.filters.supervised.instance.StratifiedRemoveFolds;

/**
 * Шаг 2 пайплайна: разбиение данных на train/test.
 *
 * Используем "стратифицированное" разбиение — это значит, что доля
 * одобренных (Y) и отклонённых (N) заявок в train и в test почти одинаковая.
 * Это важно, потому что в датасете примерно 69% одобрений и 31% отказов:
 * если разбить случайно "в лоб", в тестовой выборке может случайно оказаться
 * мало примеров одного класса, и метрики будут нестабильными.
 */
public final class Preprocessor {

    private Preprocessor() {
    }

    public static final class Split {
        public final Instances train;
        public final Instances test;

        public Split(Instances train, Instances test) {
            this.train = train;
            this.test = test;
        }
    }

    /**
     * @param data       полный датасет (класс уже должен быть назначен)
     * @param testFolds  на сколько частей делим (5 -> 1 часть = 20% на тест)
     * @param seed       фиксирует случайность, чтобы результат был воспроизводим
     */
    public static Split stratifiedSplit(Instances data, int testFolds, int seed) throws Exception {
        StratifiedRemoveFolds trainFilter = new StratifiedRemoveFolds();
        trainFilter.setNumFolds(testFolds);
        trainFilter.setFold(1);
        trainFilter.setSeed(seed);
        trainFilter.setInvertSelection(true); // true = оставить все "остальные" фолды -> это train (80%)
        trainFilter.setInputFormat(data);
        Instances train = Filter.useFilter(data, trainFilter);

        StratifiedRemoveFolds testFilter = new StratifiedRemoveFolds();
        testFilter.setNumFolds(testFolds);
        testFilter.setFold(1);
        testFilter.setSeed(seed);
        testFilter.setInvertSelection(false); // false = взять только выбранный фолд -> это test (20%)
        testFilter.setInputFormat(data);
        Instances test = Filter.useFilter(data, testFilter);

        train.setClassIndex(data.classIndex());
        test.setClassIndex(data.classIndex());
        return new Split(train, test);
    }
}
