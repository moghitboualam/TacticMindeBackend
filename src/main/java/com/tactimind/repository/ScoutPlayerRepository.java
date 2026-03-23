package com.tactimind.repository;

import com.tactimind.model.ScoutPlayer;
import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.data.jpa.repository.JpaSpecificationExecutor;
import org.springframework.stereotype.Repository;

import java.util.List;

@Repository
public interface ScoutPlayerRepository extends JpaRepository<ScoutPlayer, Long>, JpaSpecificationExecutor<ScoutPlayer> {
    
    // Find trending players
    List<ScoutPlayer> findByTrendingTrue();
    
    // Custom query could be added if JpaSpecificationExecutor is not preferred
}
