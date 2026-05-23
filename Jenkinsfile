pipeline {
    agent any

    tools {
        jdk 'java'
    }

    stages {
        

        stage('SonarQube Analysis') {
            steps {
                withSonarQubeEnv('SonarQube') {
                    script {
                        def scannerHome = tool 'SonarScanner'
                        bat "${scannerHome}\\bin\\sonar-scanner.bat -Dsonar.projectKey=MentalHealthProject -Dsonar.sources=."
                    }
                }
            }
        }

        stage('OWASP Dependency Check') {
            steps {
                bat 'dependency-check.bat --scan . --format HTML --out .'
            }
        }

    }
}