pipeline {
    agent any

    tools {
        jdk 'java'
    }

    stages {
        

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