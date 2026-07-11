#!/usr/bin/env bash

# Exit immediately if a command exits with a non-zero status
set -euo pipefail

# ANSI color codes for premium terminal output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[0;33m'
BLUE='\033[0;34m'
MAGENTA='\033[0;35m'
CYAN='\033[0;36m'
BOLD='\033[1m'
NC='\033[0m' # No Color

# File locations
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMPOSE_FILE="${SCRIPT_DIR}/docker-compose.yml"

# Helper: Print banner
print_banner() {
    echo -e "${CYAN}${BOLD}"
    echo "    __  ___  _  __                 "
    echo "   /  |/  / (_)/ / _   __ __  _____"
    echo "  / /|_/ / / // / | | / // / / ___/"
    echo " / /  / / / // /  | |/ // /_(__  ) "
    echo "/_/  /_/ /_//_/   |___/ \__,_/____/  "
    echo "                                   "
    echo -e "${NC}${BLUE}Vector Database Local Instance Control Center${NC}"
    echo -e "=================================================="
}

# Helper: Check dependencies
check_dependencies() {
    if ! command -v docker &> /dev/null; then
        echo -e "${RED}${BOLD}Error:${NC} docker is not installed. Please install Docker first." >&2
        exit 1
    fi

    # Check for docker compose plugin or standalone docker-compose
    if docker compose version &> /dev/null; then
        DOCKER_COMPOSE_CMD="docker compose"
    elif command -v docker-compose &> /dev/null; then
        DOCKER_COMPOSE_CMD="docker-compose"
    else
        echo -e "${RED}${BOLD}Error:${NC} docker-compose is not installed. Please install the Docker Compose plugin." >&2
        exit 1
    fi
}

# Helper: Print status summary
print_status() {
    echo -e "\n${BOLD}--- System Status ---${NC}"
    if ! $DOCKER_COMPOSE_CMD -f "$COMPOSE_FILE" ps | grep -q "Up"; then
        echo -e "Status: ${RED}Stopped${NC}"
        return
    fi

    $DOCKER_COMPOSE_CMD -f "$COMPOSE_FILE" ps

    echo -e "\n${GREEN}${BOLD}✓ Services are active!${NC}"
    echo -e "${BOLD}Access Endpoints:${NC}"
    echo -e "  - ${CYAN}Milvus GRPC API:${NC}  localhost:19530"
    echo -e "  - ${CYAN}Milvus REST API:${NC}  localhost:9091"
    echo -e "  - ${CYAN}Milvus WebUI:${NC}     http://localhost:9091/webui"
    echo -e "  - ${CYAN}Attu Dashboard:${NC}   http://localhost:3060 (GUI Manager)"
    echo -e "  - ${CYAN}MinIO Console:${NC}    http://localhost:9001 (Credentials: minioadmin / minioadmin)"
}

# Start services
start_milvus() {
    echo -e "${GREEN}Starting Milvus vector database...${NC}"
    $DOCKER_COMPOSE_CMD -f "$COMPOSE_FILE" up -d

    echo -e "${YELLOW}Waiting for Milvus standalone to be healthy...${NC}"
    
    # Poll health check
    local max_attempts=30
    local attempt=1
    local healthy=false

    while [ $attempt -le $max_attempts ]; do
        if curl -sf http://localhost:9091/healthz > /dev/null 2>&1; then
            healthy=true
            break
        fi
        echo -n "."
        sleep 2
        attempt=$((attempt + 1))
    done

    if [ "$healthy" = true ]; then
        echo -e "\n${GREEN}${BOLD}Milvus is healthy and ready to accept connections!${NC}"
        print_status
    else
        echo -e "\n${RED}${BOLD}Warning:${NC} Milvus healthcheck timed out. Checking logs..."
        $DOCKER_COMPOSE_CMD -f "$COMPOSE_FILE" logs --tail=20 standalone
    fi
}

# Stop services
stop_milvus() {
    echo -e "${YELLOW}Stopping Milvus services...${NC}"
    $DOCKER_COMPOSE_CMD -f "$COMPOSE_FILE" down
    echo -e "${GREEN}Stopped successfully.${NC}"
}

# Clean data
clean_milvus() {
    echo -e "${RED}${BOLD}WARNING: This will delete all your database collections, vector embeddings, and storage files!${NC}"
    read -p "Are you sure you want to proceed? (y/N) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        echo -e "${YELLOW}Destroying Milvus database and clearing volumes...${NC}"
        $DOCKER_COMPOSE_CMD -f "$COMPOSE_FILE" down -v
        # Remove volumes folder if any
        if [ -d "${SCRIPT_DIR}/volumes" ]; then
            echo -e "${YELLOW}Removing local volumes directory...${NC}"
            rm -rf "${SCRIPT_DIR}/volumes"
        fi
        echo -e "${GREEN}Cleaned up successfully.${NC}"
    else
        echo -e "${BLUE}Clean operation cancelled.${NC}"
    fi
}

# Show help
show_help() {
    echo -e "Usage: $0 [command]"
    echo
    echo "Commands:"
    echo "  start      Launch Milvus database & services (detached)"
    echo "  stop       Stop all running Milvus services"
    echo "  restart    Restart Milvus services"
    echo "  status     Check container status and view system endpoints"
    echo "  logs       Show tail logs of Milvus containers"
    echo "  clean      Stop containers and completely wipe database data/volumes"
    echo "  help       Show this help information"
    echo
}

# Initialize variables
DOCKER_COMPOSE_CMD=""

# Main entry point
check_dependencies
print_banner

# Parse command
command=${1:-"help"}

case "$command" in
    start)
        start_milvus
        ;;
    stop)
        stop_milvus
        ;;
    restart)
        stop_milvus
        start_milvus
        ;;
    status)
        print_status
        ;;
    logs)
        $DOCKER_COMPOSE_CMD -f "$COMPOSE_FILE" logs -f --tail=100
        ;;
    clean)
        clean_milvus
        ;;
    help|--help|-h)
        show_help
        ;;
    *)
        echo -e "${RED}Unknown command: $command${NC}"
        show_help
        exit 1
        ;;
esac
