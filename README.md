
---

## Titanic Dataset Imputation Assignment

* **Load Required Libraries**

  * Import `pandas` library for data manipulation.

  ```python
  import pandas as pd
  ```

* **Load Dataset**

  * Dataset is loaded from an online CSV file (Titanic dataset from Data Science Dojo GitHub).

  ```python
  url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
  df = pd.read_csv(url)
  ```

* **Check Dataset Info**

  * `.info()` method shows:

    * Total rows: 891
    * Total columns: 12
    * Data types of each column (`int64`, `float64`, `object`)
    * Missing values count per column

    ```python
    df.info()
    ```

* **Check Missing Values**

  * `.isnull().sum()` identifies missing values:

    * `Age`: 177 missing
    * `Cabin`: 687 missing
    * `Embarked`: 2 missing

    ```python
    mv = df.isnull().sum()
    print(mv)
    ```

* **Fill Missing Age Values**

  * Compute **median age for males and females** separately:

    ```python
    male_age = df[df['Sex'] == 'male']['Age'].median()
    female_age = df[df['Sex'] == 'female']['Age'].median()
    ```
  * Fill missing age based on gender:

    ```python
    df.loc[(df['Age'].isnull()) & (df['Sex'] == 'male'), 'Age'] = male_age
    df.loc[(df['Age'].isnull()) & (df['Sex'] == 'female'), 'Age'] = female_age
    ```

* **Extract Titles from Name**

  * Extract titles like `Mr`, `Mrs`, `Miss`, `Master` from the `Name` column:

    ```python
    df['Title'] = df['Name'].apply(lambda x: x.split(',')[1].split('.')[0].strip())
    ```
  * Replace variations and rare titles:

    ```python
    df['Title'] = df['Title'].replace(['Mlle', 'Ms'], 'Miss')
    df['Title'] = df['Title'].replace(['Mme'], 'Mrs')
    rare_titles = ['Dr', 'Rev', 'Col', 'Major', 'Countess', 'Lady', 'Jonkheer', 'Don', 'Dona', 'Capt', 'Sir']
    for title in rare_titles:
        df['Title'] = df['Title'].replace(title, 'Rare')
    ```

* **Fill Missing Age Using Title**

  * Compute **median age for each Title**:

    ```python
    title_ages = df.groupby('Title')['Age'].median()
    ```
  * Fill missing `Age` using median age for corresponding `Title`:

    ```python
    for title, age in title_ages.items():
        df.loc[(df['Age'].isnull()) & (df['Title'] == title), 'Age'] = age
    ```

* **Analyze Survival Rate by Title**

  * Mean survival rate per title:

    ```python
    print(df.groupby('Title')['Survived'].mean())
    ```
  * Insights:

    * `Mrs` and `Miss` have higher survival rates
    * `Mr` has lower survival rates
    * Rare titles have mixed survival rates

* **Check Missing Values After Preprocessing**

  * Age column is now fully filled
  * Some missing values remain in `Cabin` (687) and `Embarked` (2)

    ```python
    df.isnull().sum()
    ```

* **Summary**

  * Missing `Age` values handled using gender and title information
  * Titles extracted for better analysis
  * Dataset is partially cleaned and ready for further modeling

---
