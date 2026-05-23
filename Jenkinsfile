pipeline {
    agent any

    tools {
        jdk 'java'
    }

    stages {
        stage('Git Checkout') {
            steps {
                git branch: 'experimental-branch',
                url: 'git@github.com:ribhav67/Mental-Health-Risk-Prediction.git'
            }
        }

        stage('SonarQube Analysis') {
            steps {
                withSonarQubeEnv('SonarQube') {
                    bat '''
                    SonarScanner\\bin\\sonar-scanner.bat ^
                    -Dsonar.projectKey=MentalHealthProject ^
                    -Dsonar.sources=. ^
                    -Dsonar.host.url=http://localhost:9000 ^
                    -Dsonar.login=%SONAR_AUTH_TOKEN%
                    '''
                }
            }
        }
    }
}